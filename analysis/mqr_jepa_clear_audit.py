"""Replay CLEAR progress controls and recompute matched outcomes from complete manifests."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_clear_sources import source_record
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_intact_features import unpack
from analysis.mqr_jepa_intact_outcomes import Outcomes, analyze
from analysis.mqr_jepa_intact_progress import branches, reconstruct
from experiments import mqr_jepa_clear as run


def subset(data: Outcomes, keep: np.ndarray) -> Outcomes:
    """Do not promote overlapping source episodes to independent training repeats."""
    check(keep.dtype == bool and keep.shape == data.task.shape, "Wrong source mask")
    return Outcomes(data.task[keep], data.train[keep], data.start[keep], data.live[keep],
                    {k: scores[keep] for k, scores in data.success.items()})


def recheck(rows: dict) -> dict:
    """Reconstruct the plane only after all policies have returned actions."""
    ref, identity = rows["direct"], rows["identity"]
    run.compare(ref, identity)
    slots = np.flatnonzero(np.array(ref["trace"]["live_steps"]) > 25).tolist()
    if slots:
        a, b = identity["trace"]["identity_latents"]
        start = unpack(a, ref["n_eval"])[slots]
        now = unpack(b, len(slots))
    counts = {}
    entered = None
    for mode, row in rows.items():
        if mode in ("direct", "identity"):
            continue
        score = run.compare(ref, row)
        counts[mode] = dict(score, admitted=0, max_replay_error=0.)
        plans = row["trace"]["plans"]
        check(not set(plans[0]).intersection({"rotation_angle", "rotation_trace", "eligible", "admitted"}),
              "Intervened before observing the first outcome")
        if not slots:
            continue
        last = plans[1]
        check(last["slots"] == slots, "Wrong survivor order")
        trace = np.asarray(last["rotation_trace"])
        check(trace.shape == (5, 4, len(slots), start.shape[-1]), "Incomplete progress trace")
        if mode in ("progress_ring", "progress_swap"):
            check(0. <= last["max_path_norm2_error"] <= 1.e-5, "Non-orthogonal writes")
        tests = [reconstruct(x, y, trace[:, :, i], row["adapter"]) for i, (x, y)
                 in enumerate(zip(start, now, strict=True))]
        active = [v["admitted"] for v in tests]
        angles = np.array([v["angle"] for v in tests])
        check(last["eligible"] == last["admitted"] == active and (entered is None or entered == active),
              "Wrong progress threshold")
        entered = active
        check(np.max(abs(np.array(last["rotation_angle"])-angles)) <= 1.e-5 and
              score["nonzero_updates"] == int((angles > 1.e-6).sum()), "Changed rotation")
        branches(ref, row, [s for s, gate in zip(slots, active, strict=True) if not gate])
        counts[mode].update(admitted=sum(active), max_replay_error=max(v["error"] for v in tests))
    return counts


def audit(task: str, level: str, digest: str) -> dict:
    locked = run.verify_lock(digest)
    directory = run.OUT/task/level
    facts_path = run.OUT/"sources"/(task+".json")
    facts = read(facts_path)
    check(facts == source_record(task, run.MANIFESTS, run.HOME), "Input checks changed")
    names = run.arms(task)
    expected = {run.rowname(s, d, m) for s, d, m in product(run.TRAIN, run.EVAL, names)}
    check(expected == {p.name for p in directory.glob("s*-e*.json")} ==
          {p.name for p in (directory/"requests").glob("*.json")}, "Incomplete or changed public panel")
    inputs, physical = {}, {}
    estimates = {}
    outcomes = {m: [] for m in names if m != "identity"}
    starts, live, labels, outside = [], [], [], []
    for train, draw in product(run.TRAIN, run.EVAL):
        manifest = facts["manifests"][run.manifest_name(level, draw)]
        rows = {}
        for m in names:
            fn = run.rowname(train, draw, m)
            req = read(directory/"requests"/fn)
            raw = read(directory/fn)
            check(req["name"] == fn and req["input_sha"] == run.sha(facts_path)
                  and req["manifest"] == manifest["sha256"] and req["selection"] == digest
                  and locked["created_ns"] <= req["start_ns"] <= raw["rollout_started_ns"] <= raw["rollout_finished_ns"],
                  "Missing advance registration")
            run.validate(raw, task=task, train=train, draw=draw, level=level, mode=m, facts=facts, design=digest)
            physical[fn] = run.stopping.audit(raw, run.HOME, run.CLEAR)
            check(raw["stopping"] == physical[fn], "Physical audit changed")
            check(raw["physical_gpu_uuid"] == locked["sources"]["hardware"]["gpu"]
                  and raw["render_environment"] == locked["sources"]["hardware"]["render"]
                  and raw["simulation_workers"] == (12 if task == "cube" else 1)
                  and raw["script_sha256"] == run.sha(Path(run.__file__)), "Changed renderer or wrapper")
            inputs[fn] = run.sha(directory/fn)
            rows[m] = raw
            if m in outcomes:
                outcomes[m].extend(raw["episode_successes"])
        estimates[f"{train}-{draw}"] = recheck(rows)
        selected = np.zeros(100, dtype=bool)
        selected[manifest["overlap"]["outside"]] = True
        outside.extend(selected)
        starts.extend(manifest["starts"])
        labels.extend([train]*100)
        live.extend(np.array(rows["direct"]["trace"]["live_steps"]) > 25)
    data = Outcomes(np.full(len(live), task), np.array(labels), np.array(starts), np.array(live),
                    {m: np.asarray(scores, dtype=np.int64) for m, scores in outcomes.items()})
    controls = [m for m in names if m not in run.ARMS]
    masked = subset(data, np.asarray(outside))
    return dict(scope="CLEAR v0.8 paired local supplement", task=task, protocol=level, selection=digest,
                inputs=inputs, replay=estimates, physical=physical, audit=run.sha(Path(__file__)),
                full=analyze(data, "progress_ring", controls),
                outside=analyze(masked, "progress_ring", controls) if len(masked.train) else None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--task", choices=run.ORDER, required=True)
    parser.add_argument("--levels", choices=run.PROTOCOLS, nargs="+", default=run.PROTOCOLS)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for level in args.levels:
        result = audit(args.task, level, args.selection)
        path = run.OUT/args.task/level/"summary.json"
        if path.exists() or args.verify:
            check(read(path) == result, "Changed summary")
        else:
            run.e1.write_json(path, result)
        print(level, result["full"]["comparisons"]["direct"]["overall"], flush=True)


if __name__ == "__main__":
    main()
