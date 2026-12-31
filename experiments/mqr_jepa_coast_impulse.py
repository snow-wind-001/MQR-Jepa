"""Fit-only diagnostic of bounded momentum cancellation with true joint velocities."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_coast_plans as prior
from experiments import mqr_jepa_hidden_velocity as diagnostics
from mqr.jepa import coast

src, sha = prior.sources, prior.sha
VERSIONS = ("e1", "e5")
ARMS = ("direct", "residual", "full", "short", "opposite", "full_opposite",
        "half", "full_half", "pulse", "late", "random")
PILOT = 3


def roots(pilot: int) -> tuple[Path, Path]:
    location = src.CACHE/f"impulse{pilot}"
    return (location, location/"cache") if pilot else (src.BASE/"impulse", src.CACHE/"native/impulse")


def parent(version: str, pilot: int) -> tuple:
    folder, cache = prior.paths(version, PILOT if pilot else 0)
    spec = read(folder/"design.json")
    book, audit = (src.signed(folder/(name+".json")) for name in ("submitted", "audit"))
    check(spec["version"] == version and spec["pilot"] == (PILOT if pilot else 0)
          and all(sha(ROOT/k) == v for k, v in spec["files"].items())
          and audit["source"] == sha(folder/"submitted.json") and book["design"] == sha(folder/"design.json")
          and book["batches"].keys() == audit["batches"].keys() == spec["weights"].keys(),
          "Insufficient Direct verification")
    obs = src.paths(int(bool(pilot)))[0]/"observations"
    check(spec["audit"] == sha(obs/"audit.json") and spec["sources"] == sha(obs/"design.json")
          and src.signed(obs/"audit.json")["source"] == sha(obs/"submitted.json"), "Views changed")
    cfg = read(obs/"design.json")
    check(cfg["weights"] == spec["weights"] and cfg["scale"] == spec["scale"], "Unmatched weights")
    return cfg, book["batches"], cache, sha(folder/"audit.json")


def design(pilot: int) -> dict:
    files = [Path(__file__), Path(diagnostics.__file__), Path(coast.__file__), Path(prior.__file__),
             ROOT/"analysis/mqr_jepa_coast_impulse_protocol.md", ROOT/"analysis/mqr_jepa_coast_impulse.py",
             ROOT/"test_mqr_jepa_coast_impulse.py", ROOT/"analysis/mqr_jepa_hidden_velocity.py",
             ROOT/"analysis/mqr_jepa_kernel_adjoint.py"]
    specs = [parent(v, pilot) for v in VERSIONS]
    check(specs[0][0] == specs[1][0], "Different assignments between versions")
    return dict(pilot=pilot, receipts={v:item[-1] for v, item in zip(VERSIONS, specs, strict=True)},
                primary="residual", comparators=list(ARMS), observation="fit only", seed=81683,
                files={str(p.relative_to(ROOT)):sha(p) for p in files})


def jobs(pilot: int) -> list[tuple]:
    groups = []
    for v in VERSIONS:
        cfg, batch, cache, _ = parent(v, pilot)
        for k, part, weight, sl in src.blocks(int(bool(pilot))):
            if part == ("pilot" if pilot else "fit"):
                check(cfg["weights"][k] == weight, "Unexpected fit model")
                groups.append((v, k, weight, sl.start, cache, batch[k], cfg["origins"][k]))
    return groups


def physical_units(physics) -> float:
    model = physics.model
    check(np.array_equal(model.actuator_gear[:, 0], [.05, .05])
          and np.array_equal(model.dof_damping, [.01, .01]) and model.opt.timestep == .02
          and np.array_equal(model.actuator_ctrlrange, [[-1., 1.], [-1., 1.]]), "Unknown actuator")
    return float(model.opt.timestep*2*model.actuator_gear[0, 0])


def prepare(plan: np.ndarray, full: np.ndarray, short: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """[N,11,25,2], with the same direction and limit conventions at both checkpoints."""
    residual = full-short
    angle = np.asarray([np.random.default_rng([81683, int(i)]).uniform(0., 2*np.pi) for i in rows])
    random = np.stack([np.cos(angle), np.sin(angle)], 1)*np.linalg.norm(residual, axis=1, keepdims=True)

    def revise(value, **opts):
        return coast.cancel_impulse(plan, value, **opts)

    return np.stack([plan, revise(residual), revise(full), revise(short), revise(residual, gain=-1.),
                     revise(full, gain=-1.), revise(residual, gain=.5), revise(full, gain=.5),
                     revise(residual, duration=1), revise(residual, start=20), revise(random)], axis=1)


def sample(job: tuple, env, data) -> tuple:
    version, k, w, first, cache, batch, starts = job
    check(k.startswith(("fit-", "pilot-")), "Do not access held-out velocities in this diagnostic")
    obs = src.load(cache/"visible"/k, batch["policy"])
    phys = src.load(cache/"evidence"/k, batch["evidence"])
    ix = obs["slots"]
    local = []
    for i in ix:
        pair = prior.initial(data, starts[i])
        local.append(diagnostics.shadow(env, "reacher", pair, 0, int(i), obs["command"][i], 5))
    matrix = phys["inertia"]/physical_units(env.env.physics)
    short_v = np.array(local, dtype=float).reshape(-1, 2)
    s, recent = (np.einsum("nij,nj->ni", matrix, b) for b in (phys["velocity"], short_v))
    plans = prepare(obs["queue"], s, recent, ix+first)
    return obs, phys, dict(short_velocity=short_v, total=s, recent=recent, plans=plans)


def submit(item: tuple) -> tuple:
    job, cache, verify = item
    version, k, w, _, _, _, origins = job
    key = f"{version}-{k}"
    with prior.native.simulator("reacher") as env, h5py.File(src.SOURCE, "r", swmr=True) as data:
        env.reset(seed=0)
        obs, evidence, values = sample(job, env, data)
        results = [prior.execute(env, data, origins, obs["command"], obs["slots"], queue)
                   for queue in values["plans"].transpose(1, 0, 2, 3)]
        hit, stop, trajectory = [np.stack(arr, axis=1) for arr in zip(*results, strict=True)]
        check(np.array_equal(trajectory[:, 0], evidence["trajectory"])
              and np.array_equal(stop[:, 0], evidence["finish"])
              and np.array_equal(hit[:, 0], evidence["success"])
              and np.all(trajectory[:, :, :25] == trajectory[:, :1, :25]), "Control prefix or Direct drift")
        values.update(hit=hit, stop=stop, trajectory=trajectory)
    return key, dict(weight=w, starts=digest(np.asarray(origins)), arrays=src.put(cache/key, values, verify))


def mapped(fn, args) -> dict:
    folder, cache = roots(args.pilot)
    results = {}
    cases = jobs(args.pilot)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as pool:
        for key, stats in pool.map(fn, ((job, cache, args.verify) for job in cases)):
            check(key not in results, "Duplicate trial")
            results[key] = stats
            print("Checked momentum controls", key, flush=True)
    check(len(results) == len(cases), "Missing fit sources")
    return results


def collect(args) -> None:
    folder, cache = roots(args.pilot)
    spec = design(args.pilot)
    src.seal(folder/"design.json", spec, False)
    records = mapped(submit, args)
    check(spec == design(args.pilot), "Changed control")
    src.seal(folder/"submitted.json", dict(design=sha(folder/"design.json"), cells=records), args.verify)


if __name__ == "__main__":
    collect(diagnostics.options())
