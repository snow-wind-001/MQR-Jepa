"""Submit image- and JEPA-only estimates before scoring any Reacher motor change."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_coast_impulse as impulse
from mqr.jepa import coast_observer as model

src, sha = impulse.src, impulse.sha
controls = impulse.prior
PILOT = 2


def paths(pilot: int) -> tuple[Path, Path]:
    temp = src.CACHE/f"observer{pilot}"
    return (temp, temp/"cache") if pilot else (src.BASE/"observer", src.CACHE/"native/observer")


def admission(pilot: int) -> tuple[tuple[str, ...], str]:
    """Enable only laws with a net improvement in the independent fit-only test."""
    trial = PILOT if pilot else 0
    folder = impulse.roots(trial)[0]
    decision = src.signed(folder/"effects.json")
    book = src.signed(folder/"submitted.json")
    check(decision["source"] == sha(folder/"submitted.json") and book["design"] == sha(folder/"design.json")
          and read(folder/"design.json") == impulse.design(trial), "Unverified fit controls")
    support = {}
    for law in model.LAWS:
        support[law] = []
        for v in impulse.VERSIONS:
            summary = decision["summary"][v]["overall"]
            item = summary["arms"][law]
            check(item["net"] == item["gained"]-item["lost"] == item["success"]-summary["direct"]
                  and summary["n"] == src.COUNT["pilot" if pilot else "fit"], "Wrong admission denominator")
            if item["net"] > 0:
                support[law].append(v)
    check(support == decision["support"], "Different intervention gate")
    active = tuple(a for a in model.LAWS if pilot or support[a])
    check(len(active) > 0, "No primary law passed on fit")
    return active, sha(folder/"effects.json")


def design(pilot: int, gpu: str) -> dict:
    laws, parent = admission(pilot)
    refs = [Path(__file__), Path(model.__file__), Path(impulse.__file__),
            ROOT/"analysis/mqr_jepa_coast_observer.py", ROOT/"test_mqr_jepa_coast_observer.py",
            ROOT/"test_mqr_jepa_coast_submission.py", ROOT/"analysis/mqr_jepa_coast_observer_protocol.md",
            ROOT/"mqr/jepa/temporal_trust.py", ROOT/"mqr/jepa/orthogonal_innovation.py",
            ROOT/"analysis/mqr_jepa_marker_response.py"]
    return dict(pilot=pilot, primary="ring", laws=list(laws), version=list(impulse.VERSIONS),
                gpu=gpu, torch=str(torch.__version__), admission=parent, methods=list(model.METHODS),
                source="pilot" if pilot else "dev",
                files={str(k.relative_to(ROOT)):sha(k) for k in refs})


def jobs(pilot: int) -> list[tuple]:
    result = []
    where = "pilot" if pilot else "dev"
    folder, views = src.paths(int(bool(pilot)))
    images = src.signed(folder/"observations/submitted.json")["batches"]
    for v in impulse.VERSIONS:
        cfg, data, location, _ = impulse.parent(v, pilot)
        for k, part, w, sl in src.blocks(int(bool(pilot))):
            if part == where:
                result.append((v, k, w, sl.start, location, data[k], cfg["origins"][k],
                               views/"observations"/k, images[k]["rgb"]))
    return result


def visible_inputs(obs: dict, initial: np.ndarray) -> dict[str, np.ndarray]:
    """Select real slots and expose neither the goal embedding nor unused forecasts."""
    ix = obs["slots"]
    check(ix.dtype == np.int64 and np.all(ix[:-1] < ix[1:]) and np.all((ix >= 0) & (ix < len(initial))),
          "Bad decision slots")
    fields = dict(start=obs["initial"][ix, 0], pred=obs["initial"][ix, 2:6],
                  measured=obs["current"][:, 0], normalized=obs["nominal"][ix],
                  previous=obs["history"][ix], first=obs["command"][ix], queue=obs["queue"],
                  before=initial[ix], after=obs["observed"])
    check(all(len(a) == len(ix) and np.isfinite(a).all() for a in fields.values()), "Invalid input")
    return fields


def observations(job: tuple) -> tuple:
    version, k, w, first, cache, data, starts, view_path, image_signature = job
    check(k.startswith(("dev-", "pilot-")), "Disallowed development inputs")
    needed = ("initial", "current", "slots", "nominal", "history", "command", "queue", "observed")
    obs = src.load(cache/"visible"/k, {a:data["policy"][a] for a in needed})
    initial = src.load(view_path, {"rgb":image_signature})["rgb"]
    return obs["slots"], visible_inputs(obs, initial)


@torch.inference_mode()
def estimate(x: dict, laws: tuple, device: str) -> dict:
    """Estimates [N,method,2] use only inputs received by the second decision."""
    n = len(x["start"])
    if not n:
        m = len(model.METHODS)
        return dict(valid=np.empty(0, bool), bend=np.empty((0, 2)), knots=np.empty((0, m, 6)),
                    full=np.empty((0, m, 2)), recent=np.empty((0, m, 2)), energy=np.empty((0, m)),
                    plans=np.empty((0, len(laws), m, 25, 2), np.float32))

    def tensor(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.copy(a), device=device)

    c0, ok0 = model.extent(x["before"])
    c1, ok1 = model.extent(x["after"])
    bend, valid = np.stack([c0, c1], 1), ok0 & ok1
    start, nominal, measured, hist, first = (tensor(x[a]) for a in (
        "start", "normalized", "measured", "previous", "first"))
    # No fifth prediction or goal latent is passed to the observer.
    path = model.Path(start, torch.cat([tensor(x["pred"]), measured[:, None]], 1), nominal)
    b = tensor(bend)
    knots, full, recent, energy, plans = [], [], [], [], []
    for method in model.METHODS:
        nodes = model.smooth(path, measured, b, method)
        momentum = model.propagate(nodes, hist, first, method)
        knots.append(nodes)
        full.append(momentum.full)
        recent.append(momentum.recent)
        energy.append(momentum.energy_error)
        plans.append(np.stack([model.revise(x["queue"], momentum, valid, law) for law in laws], axis=1))
    y = {k:torch.stack(v, dim=1).cpu().numpy() for k, v in (
        ("knots", knots), ("full", full), ("recent", recent), ("energy", energy))}
    check(np.max(y["energy"]) < 1.e-12 and np.isfinite(y["knots"]).all(),
          "Unstable observer")
    return dict(valid=valid, bend=bend, plans=np.stack(plans, 2), **y)


def submit(args) -> None:
    gpu = controls.paper.device()
    folder, cache = paths(args.pilot)
    spec = design(args.pilot, gpu)
    src.seal(folder/"design.json", spec, False)
    records = {}
    for job in jobs(args.pilot):
        v, k, w = job[:3]
        key = f"{v}-{k}"
        ix, x = observations(job)
        y = estimate(x, tuple(spec["laws"]), "cuda:0")
        records[key] = dict(weight=w, origins=digest(np.asarray(job[6])), slots=digest(ix),
                            inputs={a:digest(b) for a, b in x.items()}, arrays=src.put(cache/key, y, args.verify))
        print("Submitted causal momentum", key, flush=True)
    check(spec == design(args.pilot, gpu), "Observer changed")
    src.seal(folder/"submitted.json", dict(design=sha(folder/"design.json"), cells=records), args.verify)


if __name__ == "__main__":
    submit(src.options())
