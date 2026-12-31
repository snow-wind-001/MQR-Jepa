"""Execute only previously committed delayed-readout requests on native Reacher."""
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
from experiments import mqr_jepa_coast_observer as observer

src, sha = observer.src, observer.sha
impulse, prior = observer.impulse, observer.controls


def paths(pilot: int) -> tuple[Path, Path]:
    temp = src.CACHE/f"momentum{pilot}"
    return (temp, temp/"cache") if pilot else (src.BASE/"commands", src.CACHE/"native/commands")


def parent(pilot: int) -> tuple:
    practice = int(bool(pilot))
    folder, cache = observer.paths(practice)
    book = src.signed(folder/"submitted.json")
    audit = src.signed(folder/"audit.json")
    reference = read(folder/"design.json")
    check(reference == observer.design(practice, reference["gpu"]) and book["design"] == sha(folder/"design.json")
          and audit["source"] == sha(folder/"submitted.json") and audit["cells"].keys() == book["cells"].keys(),
          "Plans must be fully verified before scoring")
    for key, values in audit["cells"].items():
        check(values["requests"] == book["cells"][key]["arrays"]["plans"], "Mismatched requests")
    return reference, cache, book["cells"], sha(folder/"audit.json")


def design(pilot: int) -> dict:
    cfg, _, _, signature = parent(pilot)
    files = [Path(__file__), ROOT/"analysis/mqr_jepa_coast_control.py",
             ROOT/"test_mqr_jepa_coast_control.py", ROOT/"analysis/mqr_jepa_coast_impulse.py",
             ROOT/"analysis/mqr_jepa_directional_memory.py", ROOT/"analysis/mqr_jepa_predictor_confirmation.py"]
    methods = ["direct"]+[a+"-"+m for a in cfg["laws"] for m in cfg["methods"]]
    return dict(pilot=pilot, verified=signature, laws=cfg["laws"], arms=methods,
                bootstrap_seed=819101, draws=10000, primary="ring",
                files={str(a.relative_to(ROOT)):sha(a) for a in files})


def cases(pilot: int) -> list[tuple]:
    cfg, cache, batches, _ = parent(pilot)
    jobs = []
    for job in observer.jobs(int(bool(pilot))):
        v, k = job[:2]
        key = f"{v}-{k}"
        check(k.startswith(cfg["source"]+"-"), "Forbidden split")
        jobs.append((job, cache/key, batches[key]))
    check(len(jobs) == len(batches), "Incomplete proposal set")
    return jobs


def assemble(base: np.ndarray, revised: np.ndarray) -> np.ndarray:
    n = len(base)
    check(base.shape == (n, 25, 2) and revised.ndim == 5 and revised.shape[:1] == (n,)
          and revised.shape[-2:] == (25, 2) and base.dtype == revised.dtype == np.float32
          and np.isfinite(revised).all() and np.all(revised[..., 5:, :] == base[:, None, None, 5:]),
          "Unexpected queue extension")
    return np.concatenate((base[:, None], revised.reshape(n, revised.shape[1]*revised.shape[2], 25, 2)), 1)


def map_duplicates(queues: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Share only byte-identical complete second plans within one and the same slot."""
    index, unique = np.zeros(queues.shape[:2], np.int64), []
    for i, row in enumerate(queues):
        previous = {}
        for j, u in enumerate(row):
            key = u.tobytes()
            if key not in previous:
                previous[key] = len(unique)
                unique.append((i, j))
            index[i, j] = previous[key]
    return index, unique


def replay(item: tuple) -> tuple:
    (job, source, record), cache, verify = item
    v, k, w, first, location, batch, starts = job[:7]
    key = f"{v}-{k}"
    obs = src.load(location/"visible"/k, batch["policy"])
    truth = src.load(location/"evidence"/k, batch["evidence"])
    proposal = src.load(source, record["arrays"])
    slots = obs["slots"]
    check(record["origins"] == digest(np.asarray(starts)) and record["slots"] == digest(slots)
          and record["weight"] == w and np.array_equal(slots, np.flatnonzero(~truth["hit"])), "Source mismatch")
    plans = assemble(obs["queue"], proposal["plans"])
    ids, unique = map_duplicates(plans)
    counts = len(unique)
    events = np.zeros((counts, 3), np.int64)
    paths = np.zeros((counts, 50, 2), float)
    short = np.zeros((len(slots), 2), float)
    with h5py.File(src.SOURCE, "r", swmr=True) as f, prior.native.simulator("reacher") as env:
        for i, slot in enumerate(slots):
            pair = prior.initial(f, starts[slot])
            short[i] = impulse.diagnostics.shadow(env, "reacher", pair, 0, int(slot), obs["command"][slot], 5)
        for j, (i, arm) in enumerate(unique):
            slot = int(slots[i])
            u = np.vstack((obs["command"][slot], plans[i, arm]))
            hit, trace = prior.native.execute(env, "reacher", prior.initial(f, starts[slot]), 11, slot, u)
            ticks = int(round(env.env.physics.data.time/.02))
            events[j] = int(hit), len(trace), ticks
            paths[j, :len(trace)] = trace
            check(25 < len(trace) <= 50 and (hit or len(trace) == 50)
                  and np.array_equal(trace[:25], truth["path"][slot]), "Different prefix after replan")
            if arm == 0:
                check(hit == truth["success"][i] and len(trace) == truth["finish"][i]
                      and np.array_equal(paths[j], truth["trajectory"][i]), "Replayed Direct differs")
    values = dict(mapping=ids, events=events, paths=paths, shadow=short)
    return key, dict(weight=w, origins=digest(np.array(starts)), queues=digest(plans),
                     arrays=src.put(cache/key, values, verify))


def mapped(args, fn, rows: list) -> dict:
    result = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as pool:
        for key, log in pool.map(fn, rows):
            check(key not in result, "Duplicate control cell")
            result[key] = log
            print("Checked committed motor control", key, flush=True)
    check(len(result) == len(rows), "Missing native execution")
    return result


def collect(args) -> None:
    folder, cache = paths(args.pilot)
    spec = design(args.pilot)
    src.seal(folder/"design.json", spec, False)
    batch = mapped(args, replay, [(job, cache, args.verify) for job in cases(args.pilot)])
    check(spec == design(args.pilot), "Changed inputs")
    src.seal(folder/"submitted.json", dict(design=sha(folder/"design.json"), cells=batch), args.verify)


if __name__ == "__main__":
    collect(impulse.diagnostics.options())
