"""Independent CPU Cube replays, one complete 100-start branch per job."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_cube_replay as resets
from analysis import mqr_jepa_temporal_world as checker
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read

run, sha, clips = checker.run, checker.sha, checker.clips
OUT = run.OUT.parent/"cube_audit/groups"
SELECTION = dict(temporal_world="c441b8e0793dcbec43d04357891fab83724d7f177836abc1f91d73068789337f",
                 e5_study="e22d7991edb1a7bae56aa6cdee1b9d9ebfe02ec41bf920ae3e00965b785a809c")
FAILED = "a011dcfc20394456e29be91781e240c0d62f20752190a87b5a5fa0b8b84a6aab"


def folders(study: str) -> tuple[Path, Path]:
    if study == "temporal_world":
        return run.OUT/"mesa", run.CACHE/"formal/mesa"
    check(study == "e5_study", "Unknown Cube study")
    return run.OUT.parent/"e5_causal/mesa", clips.HOME/"cache/e5-causal/public/mesa"


def design(study: str) -> dict:
    folder, _ = folders(study)
    lock = SELECTION[study]
    files = (Path(__file__), Path(resets.__file__), Path(resets.cube.__file__), Path(checker.__file__),
             Path(checker.replay.__file__), ROOT/"analysis/mqr_jepa_cube_groups_protocol.md",
             ROOT/"analysis/mqr_jepa_temporal_prefix.py", ROOT/"analysis/mqr_jepa_cube_replay_protocol.md")
    check(sha(folder/"design.json") == lock and
          sha(clips.HOME/"log/temporal_world-mesa-cube-audit-1.log") == FAILED, "Changed selection or failure")
    return dict(selection=lock, failed=FAILED, resets=resets.cube.RULE, draw=11,
                code={str(p.relative_to(ROOT)):sha(p) for p in files},
                sources=checker.sources(folder, "cube", lock))


def token(base: dict, label: str) -> str:
    return run.kernel.name("cube", base["train_seed"], base["eval_seed"])+"/"+label


def signature(base: dict, first: dict, log: dict, live: dict, plan: dict, stats: np.ndarray) -> dict:
    """The two checks must reference the same raw images, commands and physical paths."""
    check(base["task"] == "cube" and len(base["starts"]) == 100 and stats.shape == (2, 5)
          and digest(stats) == base["trace"]["action_statistics_sha256"], "Not the assigned Cube batch")
    return dict(starts=digest(np.asarray(base["starts"], np.int64)), scale=digest(stats), slots=log["slots"],
                inputs=log.get("inputs", {}), calls=log.get("calls", {}),
                first={k:digest(v) for k,v in first.items()}, live={k:digest(v) for k,v in live.items()},
                plan={k:digest(v) for k,v in plan.items()})


def jobs(study: str) -> list:
    folder, _ = folders(study)
    cfg = read(folder/"design.json")["design"]
    work = []
    for w in cfg["weights"]:
        for d in cfg["draws"]:
            key = run.kernel.name("cube", w, d)
            row = run.record(folder, SELECTION[study], "branch", 1, "cube", key)["stages"]
            start = "first" if study == "temporal_world" else "origin"
            for group in row:
                if group == start:
                    continue
                entry = row[group]["saved"]
                if entry["log"].get("reused", False):
                    check(group.startswith("sensor_") and not entry["arrays"], "Unregistered reuse")
                    continue
                work.extend((study, w, d, start, group, label) for label in entry["arrays"] if label != "live")
    check(len(set(work)) == len(work) and len(work) >= 9, "Incomplete physical jobs")
    return work


def one(job: tuple) -> tuple:
    """Use the original independent native checks on a single suffix, including all early hits."""
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401

    cv2.setNumThreads(1)
    study, w, d, start, group, label = job
    key = run.kernel.name("cube", w, d)
    folder, cache = folders(study)
    cfg = read(folder/"design.json")["design"]
    left, right = [run.record(folder, SELECTION[study], "branch", j, "cube", key)["stages"] for j in (1, 2)]
    def load(name):
        return checker.load_group(cache/key, name, left, right, "cube")
    raw = group.removeprefix("sensor_")
    first = load(start)[1][raw]
    log, rows = load(group)
    # The sensor control changes only the processing of the observed frame.
    live = rows["live"] if group == raw else load(raw)[1]["live"]
    with h5py.File(clips.HOME/"datasets"/(TASKS["cube"]+".h5"), "r", swmr=True) as archive:
        base = run.kernel.references(cfg, "cube", w, d)[0]
        scaler = run.kernel.normalization("cube", archive, False)
        scale = np.stack((scaler.mean_, scaler.scale_))
        inputs = signature(base, first, log, live, rows[label], scale)
        with run.prior.simulator("cube") as env, resets.paired_reset() as trace:
            report = checker.replay.physical(env, archive, base, first, log, {"live":live, label:rows[label]}, scale)
    check(trace["resets"] == 100+len(log["slots"]) and report["live"] == len(log["slots"])
          and report["max_position_error"] <= 1.e-8, "Incomplete native trace")
    return token(base, label), dict(inputs=inputs, report=report, trace=trace)


class Receipts:
    """Consume the exact physical receipts once in the separate frozen-model pass."""
    def __init__(self, rows: dict):
        self.rows = dict(rows)

    def physical(self, env, archive, base, first, log, plans, stats):
        check("live" in plans and len(plans) > 1, "Missing simulation data")
        maximum = 0.
        for label, commands in plans.items():
            if label == "live":
                continue
            key = token(base, label)
            check(key in self.rows, "Missing or duplicate native record")
            row = self.rows.pop(key)
            n = len(log["slots"])
            check(row["inputs"] == signature(base, first, log, plans["live"], commands, stats)
                  and row["trace"]["resets"] == 100+n and len(row["trace"]["states"]) == 64
                  and row["report"]["live"] == n and 0. <= row["report"]["max_position_error"] <= 1.e-8,
                  "The model path is not the verified native path")
            maximum = max(maximum, row["report"]["max_position_error"])
        return dict(max_position_error=maximum, live=len(log["slots"]))


def collect(args) -> None:
    study = args.study
    specification = design(study)
    tasks = jobs(study)
    check(1 <= args.workers <= 16, "Invalid worker count")
    if args.pilot:
        tasks = tasks[:1]
    target = OUT/study
    if not args.pilot:
        clips.save(target/"design.json", specification, args.verify)
    part = target/("second" if args.verify else "first")
    data = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        pending = {}
        for job in tasks:
            _, w, d, _, group, label = job
            key = run.kernel.name("cube", w, d)+"/"+label
            path = part/(key+".json")
            if not args.pilot and args.resume and path.exists():
                item = read(path)
                check(item["job"] == list(job) and item["design"] == sha(target/"design.json"),
                      "Foreign partial Cube record")
                data[key] = item["row"]
            else:
                pending[pool.submit(one, job)] = job
        for f in as_completed(pending):
            job = pending[f]
            key, row = f.result()
            check(key not in data, "Duplicated physics result")
            if not args.pilot:
                record = dict(job=list(job), design=sha(target/"design.json"), row=row)
                if args.verify:
                    check(read(target/"first"/(key+".json")) == record, "Different Cube re-execution")
                clips.save(part/(key+".json"), record, False)
            data[key] = row
            print("Rebuilt independent group", study, key, len(data), len(tasks), flush=True)
    check(design(study) == specification and len(data) == len(tasks), "Incomplete Cube replay")
    if not args.pilot:
        clips.save(target/"physics.json", dict(design=sha(target/"design.json"), rows=data), args.verify)
        if args.verify:
            clips.save(target/"physics.verified.json", dict(record=sha(target/"physics.json")), False)
    print("Verified Cube physics", study, len(data), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", choices=SELECTION, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--pilot", action="store_true")
    collect(p.parse_args())
