"""Generate paired action-order interventions on *fit* sources only, with native PushT."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_twins_physics as twins

clips, sha = twins.clips, twins.sha
OUT = clips.OUT / "intervention"
CACHE = clips.CACHE / "intervention"
COUNT, WIDTH, SEED = 4096, 16, 70979


def origins(pilot: bool) -> list:
    """Fixed adjacent pairs. Never load a probe or benchmark sample into this study."""
    plan, _ = twins.manifests()
    check(plan["splits"]["fit"] == COUNT, "Wrong training source count")
    return plan["windows"][:4 if pilot else COUNT]


def design() -> dict:
    files = (Path(__file__), ROOT/"analysis/mqr_jepa_intervention_physics.py",
             ROOT/"analysis/mqr_jepa_intervention_physics_protocol.md",
             ROOT/"test_mqr_jepa_intervention_physics.py")
    check(SEED > 60791 + 372 and not (SEED - 60791) % 2, "Overlapping or mispaired seeds")
    return dict(source=twins.setup(), count=COUNT, width=WIDTH, seed=SEED,
                code={str(f.relative_to(ROOT)): sha(f) for f in files})


def slices(archive, pilot: bool):
    """Yield physical inputs and the hashes of associated, independently stored training clips."""
    plan, raw = twins.manifests()
    scale = [np.array(plan["normalization"][k], np.float32) for k in ("mean", "std")]
    starts = origins(pilot)
    check(len({e for e, t in starts}) == len(starts), "Duplicate fit origin")
    for key, offset in clips.batches():
        if not key.startswith("fit-") or offset.start >= len(starts):
            continue
        saved = raw["samples"][key]
        x, s, u = (clips.load(clips.CACHE/k/(key+".npy"), saved[k])
                   for k in ("pixels", "state", "command"))
        actual = starts[offset]
        for j in range(0, len(actual), WIDTH):
            idx = slice(j, j + min(WIDTH, len(actual) - j))
            actions = []
            for row, (e, t) in enumerate(actual[idx], j):
                check(0 <= t and t + 25 < int(archive["ep_len"][e]), "Crossed fit episode")
                lo = int(archive["ep_offset"][e]) + t
                a = archive["action"][lo:lo+25]
                check(a.shape == (25, 2) and a.dtype == np.float32 and np.isfinite(a).all()
                      and np.array_equal((a - scale[0]) / scale[1], u[row, :5].reshape(25, 2))
                      and np.array_equal(x[row, 0], archive["pixels"][lo])
                      and np.array_equal(s[row, [0, 5]], archive["state"][lo:lo+26:25]),
                      "Changed archived training input")
                actions.append(a)
            yield (offset.start+j, actual[idx], s[idx][:, [0, 5]], np.stack(actions), digest(x[idx, 0]))


def validate_block(i: int, starts: list, pilot: bool) -> None:
    if (i < 0 or i % WIDTH or i + len(starts) > COUNT or len(starts) != (4 if pilot else WIDTH)
            or (pilot and i != 0)):
        raise ValueError("Invalid fit batch index")


def generate(job: tuple) -> tuple:
    i, starts, states, actions, camera, pilot, verify = job
    validate_block(i, starts, pilot)
    check(len(states) == len(actions) == len(starts), "Different batch lengths")
    rows = twins.simulate(states, actions, SEED - 60791 + i)
    signatures = {k: digest(v) if pilot else clips.array(CACHE/"physics"/str(i)/(k+".npy"), v, verify)
                  for k, v in rows.items()}
    return i, dict(origins=starts, state=digest(states), command=digest(actions), image=camera, rows=signatures)


def options(description: str):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--workers", type=int, default=6)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    check(1 <= args.workers <= 8, "Invalid number of physics workers")
    return args


def run(args) -> None:
    import h5py
    import hdf5plugin  # noqa: F401

    setup = design()
    if not args.pilot:
        clips.save(OUT/"physics_design.json", setup, args.verify)
    with h5py.File(clips.SOURCE, "r", swmr=True) as f:
        jobs = [(*part, args.pilot, args.verify) for part in slices(f, args.pilot)]
    reference = origins(args.pilot)
    check([origin for job in jobs for origin in job[1]] == reference, "Wrong fit panel")
    receipt = dict(design=setup, shards={})
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for j, (i, data) in enumerate(pool.map(generate, jobs)):
            check(i == j * WIDTH, "Unexpected worker order")
            receipt["shards"][str(i)] = data
            print("Submitted order intervention", i, flush=True)
    check(len(receipt["shards"]) == len(jobs) and setup == design(), "Partial or changed inputs")
    if not args.pilot:
        path = OUT/"physics.json"
        clips.save(path, receipt, args.verify)
        if args.verify:
            clips.save(OUT/"physics.verified.json", dict(record=sha(path)), False)
    print("Verified training trajectories", len(reference) * 4, flush=True)


if __name__ == "__main__":
    run(options(__doc__))
