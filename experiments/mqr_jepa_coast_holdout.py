"""Independent Reacher sources and original Direct controls for the momentum experiment.

Run each of views, e1 and e5 in a fresh interpreter. Prepare and replay are
separate processes so models from different releases are never imported together.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_e5_runtime as paper


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("views", "e1", "e5"))
    p.add_argument("--practice", action="store_true", help="Reuse the existing 96 wiring sources only")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--verify", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    flags = options()
    if flags.stage == "e5":
        device, runtime = paper.device(), paper.start()

from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis import mqr_jepa_coast_sources as cameras
from analysis import mqr_jepa_coast_plans as reference
from experiments import mqr_jepa_coast_plans as base

src, sha = base.sources, base.sha
PROTOCOL = ROOT / "analysis/mqr_jepa_coast_confirmation_protocol.md"


def paths(practice: bool) -> tuple[Path, Path]:
    if practice:
        branch = src.CACHE / "confirmation-practice"
        return branch, branch / "cache"
    return src.BASE / "confirmation", src.CACHE / "confirmation"


def eligible() -> dict:
    """Read only the independently replayed development gate before sourcing new observations."""
    dev = src.BASE / "commands"
    decision = src.signed(dev / "effects.json")
    submitted = src.signed(dev / "submitted.json")
    d = decision["summary"]
    checks = read(dev / "design.json")
    check(decision["source"] == sha(dev / "submitted.json")
          and submitted["design"] == sha(dev / "design.json")
          and checks["pilot"] == 0 and checks["primary"] == "ring"
          and set(d["versions"]) == {"e1", "e5"} and d["decision"]["decision"] == "residual"
          and all(sha(ROOT / f) == h for f, h in checks["files"].items()), "Changed development decision")
    net = np.zeros(3, np.int64)
    for result in d["versions"].values():
        m = result["counts"]["residual-ring"]
        err = result["errors"]["residual"]["all"]
        check(result["n"] == src.COUNT["dev"] and m["net"] > 0 and sum(m["by_weight"]) == m["net"]
              and err["methods"]["ring"]["mse"] < err["zero"], "Failed development gate")
        net += m["by_weight"]
    check(sum(net > 0) >= 2, "Insufficient checkpoint support")
    return dict(development=sha(dev / "effects.json"), protocol=sha(PROTOCOL),
                allocation=sha(src.BASE / "observations/design.json"), runner=sha(Path(__file__)))


def assignments(parts: dict, committed: dict, practice: bool) -> tuple[dict, dict]:
    """Require the exact preallocated order, no repeated or reused episodes and complete batches."""
    check({k: digest(v) for k, v in parts.items()} == committed and parts.keys() == src.COUNT.keys(),
          "Source allocation changed")
    for k, v in parts.items():
        check(v.shape == (src.COUNT[k], 2) and v.dtype.kind in "iu" and np.all(v >= 0),
              "Unexpected source array")
    ids = np.concatenate(list(parts.values()))[:, 0]
    check(len(np.unique(ids)) == len(ids), "A Reacher trajectory crosses source groups")
    name = "pilot" if practice else "confirm"
    batches = parts[name].reshape(-1, src.BATCH, 2)
    check(len(batches) % len(TRAIN) == 0, "Unbalanced holdout")
    origins = {f"{name}-{i:03}": b.tolist() for i, b in enumerate(batches)}
    return origins, {key: TRAIN[i % len(TRAIN)] for i, key in enumerate(origins)}


def configuration(practice: bool) -> dict:
    admission = eligible()
    with h5py.File(src.SOURCE, "r", swmr=True) as f:
        lengths = f["ep_len"][:].astype(np.int64)
    previous = read(src.BASE / "observations/design.json")
    check(previous == src.design(0, lengths), "Changed source generator")
    groups, _ = src.approved(lengths)
    origins, weights = assignments(groups, previous["allocation"], practice)
    return dict(practice=practice, admission=admission, origins=origins, weights=weights,
                scale=previous["scale"], history=5, interval=25, max_steps=50, camera="nvidia")


def receipt(path: Path, design: dict, audit: bool) -> dict:
    record = src.signed(path / "submitted.json")
    check(read(path / "design.json") == design and record["design"] == sha(path / "design.json")
          and record["batches"].keys() == design["weights"].keys(), "Stale inputs or missing sources")
    if audit:
        check_book = src.signed(path / "audit.json")
        check(check_book["source"] == sha(path / "submitted.json")
              and check_book["batches"].keys() == record["batches"].keys(), "Incomplete replay")
    return record


def views(args: argparse.Namespace) -> None:
    folder, cache = paths(args.practice)
    where = folder / "views"
    spec = configuration(args.practice)
    src.seal(where / "design.json", spec, False)
    old = receipt(where, spec, False) if args.audit else None
    batches = {}
    with h5py.File(src.SOURCE, "r", swmr=True, rdcc_nbytes=64 << 20) as f:
        for key, starts in spec["origins"].items():
            location = cache / "views" / key
            if args.audit:
                x = src.load(location, old["batches"][key])
                batches[key] = dict(padding=cameras.reconstruct(f, starts, x), origins=digest(np.asarray(starts)))
            else:
                batches[key] = src.put(location, src.inputs(f, starts), args.verify)
            print("Checked camera inputs", key, flush=True)
    check(spec == configuration(args.practice), "Changed sources")
    if args.audit:
        src.seal(where / "audit.json", dict(source=sha(where / "submitted.json"), batches=batches), args.verify)
    else:
        src.seal(where / "submitted.json", dict(design=sha(where / "design.json"), batches=batches), args.verify)


def release(practice: bool, version: str, gpu: str, config: dict) -> dict:
    """Reuse the exact original solver, backend and model fingerprints from development."""
    folder, _ = paths(practice)
    current = base.design(version, 0, gpu)
    check(current == read(src.BASE / version / "design.json"), "Different Direct solver or camera")
    return dict(version=version, practice=practice, weights=config["weights"], runtime=current,
                inputs=sha(folder / "views/design.json"), audit=sha(folder / "views/audit.json"))


def original(args: argparse.Namespace, gpu: str, rt) -> None:
    import cv2
    cv2.setNumThreads(1)
    version = args.stage
    folder, cache = paths(args.practice)
    cfg = configuration(args.practice)
    views_book = receipt(folder / "views", cfg, True)
    where = folder / version
    spec = release(args.practice, version, gpu, cfg)
    src.seal(where / "design.json", spec, False)
    old = receipt(where, spec, False) if args.audit else None
    scale = np.array(cfg["scale"])
    pre = (rt.utils.get_img_preprocessor("pixels", "pixels", 224) if args.audit else
           base.processor(version, rt, scale))
    batches = {}
    with base.math_mode(version), h5py.File(src.SOURCE, "r", swmr=True) as data, base.native.simulator("reacher") as env:
        env.reset(seed=9 if args.audit else 41)
        env.render()
        gl = base.backend.graphics(env, "nvidia")
        facts = base.backend.fingerprint(env)
        known = read(base.backend.output("nvidia"))
        check(gl == known["gl"] and facts == known["facts"]["model"], "Unexpected Reacher backend")
        if old:
            check(gl == old["renderer"] and facts == old["physics"], "Backend changed during replay")
        for weight in TRAIN:
            with base.frozen(version, rt, weight) as net:
                for key, w in cfg["weights"].items():
                    if w != weight:
                        continue
                    starts = cfg["origins"][key]
                    x = src.load(cache / "views" / key, views_book["batches"][key])
                    visible, private = [cache / version / name / key for name in ("visible", "evidence")]
                    if not args.audit:
                        log, obs, y = base.record(version, net, pre, env, data, starts, x, scale)
                        batches[key] = dict(calls=log, policy=src.put(visible, obs, args.verify),
                                            evidence=src.put(private, y, args.verify))
                    else:
                        entry = old["batches"][key]
                        obs = src.load(visible, entry["policy"])
                        y = src.load(private, entry["evidence"])
                        slots = obs["slots"]
                        reference.proposal(version, net, pre, x["rgb"], x["goal"], x["history"], scale,
                                           entry["calls"]["first"], obs["initial"], obs["nominal"], obs["command"])
                        reference.physics(env, data, starts, x, obs, y)
                        reference.proposal(version, net, pre, obs["observed"], x["goal"][slots],
                                           obs["command"][slots, -5:], scale, entry["calls"]["second"],
                                           obs["current"], obs["proposed"], obs["queue"])
                        batches[key] = dict(origins=digest(np.array(starts)), slots=digest(slots),
                                            camera=int(y["same_camera"].sum()), n=len(starts))
                    print("Checked original Direct", version, key, flush=True)
    check(cfg == configuration(args.practice) and spec == release(args.practice, version, gpu, cfg)
          and batches.keys() == cfg["weights"].keys(), "Changed observations or model")
    if args.audit:
        src.seal(where / "audit.json", dict(source=sha(where / "submitted.json"), batches=batches), args.verify)
    else:
        src.seal(where / "submitted.json", dict(design=sha(where / "design.json"), batches=batches,
                 renderer=gl, physics=facts), args.verify)


if __name__ == "__main__":
    if flags.stage == "views":
        views(flags)
    else:
        if flags.stage == "e1":
            device, runtime = base.boot("e1")
        original(flags, device, runtime)
