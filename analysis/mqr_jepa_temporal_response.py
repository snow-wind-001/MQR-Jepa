"""Rebuild response-based control and compare against signed earlier decisions."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_response_reference as ref
from analysis import mqr_jepa_temporal_replan as replay
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from experiments import mqr_jepa_temporal_response as trial

sha, kernel, clips, fork = trial.sha, trial.kernel, trial.clips, trial.fork
ARMS = trial.ARMS


def tensors(data: dict) -> dict:
    return {k:x for k,x in data.items() if k not in ("positions", "stops", "hits", "sent")}


def boundary_error(first: dict, old: tuple, z: np.ndarray, slots: list) -> dict:
    """Compare precommitted estimates to the same actually observed visual endpoint."""
    arrived = z[:, 0].astype(float)
    error = arrived-old[0][slots, -1]
    revised = error-first["displacement"][slots]
    return dict(slots=slots, nominal=np.mean(error**2, 1).tolist(), revised=np.mean(revised**2, 1).tolist())


def drop_check(complete: dict, dropped: dict) -> None:
    check(all(np.array_equal(complete[k], dropped[k])
              for k in ("shrink", "gradient", "error", "beta", "factor", "response"))
          and np.array_equal(complete["weights"][:, 0], dropped["weights"][:, 0])
          and np.all(dropped["weights"][:, 1]==0)
          and np.allclose(complete["step"].astype(float).mean(1, keepdims=True),
                          dropped["step"], atol=1.e-7, rtol=1.e-6),
          "The shared direction or the clipping changed")


def verify_branch(env, model, pre, archive, base: dict, stats: np.ndarray, old: tuple, goal: np.ndarray,
                  first: str, log: dict, records: dict) -> dict:
    names = {k for k,v in ARMS.items() if v.first==first}
    check(set(records)=={"prefix", "live", *names}, "Wrong branch roster")
    start = records["prefix"]
    prefix = ref.verify(model, old, goal, tensors(start), first, None)
    plans = {k:x for k,x in records.items() if k!="prefix"}
    audit = replay.physical(env, archive, base, start, log, plans, stats)
    audit.update(prefix=prefix)
    slots = log["slots"]
    if not slots:
        check(all(set(tensors(plans[n]))=={"actions"} and plans[n]["actions"].shape==old[1][:0].shape
                  for n in names), "Unexpected post-terminal solver call")
        return audit
    data = records["live"]
    seen, u = data["seen"], data["nominal"]
    replay.verify_input(model, pre, data["rgb"], data["target"], data["history"], stats,
                        log["inputs"], seen, u)
    counts = log["calls"]
    check([len(counts[k]) for k in ("encoder","predictor","intent_actor","action_encoder")]==[2,5,5,11]
          and [x[0][1] for x in counts["predictor"]]==[1,2,3,3,3]
          and all(x[0][0]==len(slots) for keys in counts.values() for x in keys),
          "Unexpected per-proposal budget")
    trajectory = replay.trajectory(seen, u)
    if first!="direct":
        audit.update(measurement=boundary_error(start, old, trajectory[0], slots))
    audit["second"] = {}
    for k in sorted(names):
        context = old, start, slots, ARMS[k]
        audit["second"][k] = ref.verify(model, trajectory, seen[:, 1], tensors(plans[k]),
                                       ARMS[k].second, context)
    if first=="ring":
        drop_check(records["ring"], records["ring_drop"])
        for k in ("ring_feedback", "ring_nominal", "ring_drop"):
            check(np.array_equal(plans[k]["beta"], plans["ring"]["beta"]), "Changed feedback coefficient")
        check(np.array_equal(plans["ring"]["error"], plans["ring_feedback"]["error"]),
              "Changed error for the same feedback")
    return audit


def audit(args) -> None:
    gpu = fork.e1.bind_gpu()
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    scope, pilot = args.scope, args.pilot
    folder, cache = trial.root(scope, pilot)
    spec = trial.design(gpu, scope, pilot)
    old_root = fork.root(scope, False)
    previous, manifest, _ = trial.audit.released(old_root[0])
    source = folder/"submitted.json"
    book = read(source)
    check(read(folder/"design.json")==spec and book["design"]==sha(folder/"design.json")
          and (pilot or read(folder/"submitted.verified.json")==dict(record=sha(source))),
          "Not a verified panel")
    report = dict(source=sha(source), batches={})
    if scope=="cube" and not pilot:
        repeated = read(folder/"cube_positions.json")
        report["cube_positions"] = sha(folder/"cube_positions.json")
    pre, _ = replay.image.preprocess()
    with sdpa_kernel_context("math"):
        for task,w in trial.GRID(scope, bool(pilot)):
            key = kernel.name(task, w, fork.prior.DATA[task][1])
            base, stats, seen, u = fork.prior.starts(task, w, scope=="nvidia")
            old = replay.trajectory(seen, u)
            checks, rows, prefixes = {}, {}, {}
            with (kernel.load_model(evaluator, task, w) as model, fork.prior.simulator(task) as env,
                  h5py.File(clips.HOME/"datasets"/(TASKS[task]+".h5"), "r", swmr=True) as source_h5):
                archive = fork.view(task, source_h5, base["starts"])
                replay.verify_archive(pre, base, archive, stats, seen, u, model)
                check(set(book["batches"][key])==set(trial.FIRST), "Unscheduled metrics")
                for first,stage in book["batches"][key].items():
                    dest = cache/key/first
                    data = replay.read_case(dest, stage)
                    if scope=="cube" and not pilot:
                        replay.prefix.audit_cube(dest, {k:x for k,x in data.items() if k!="live"}, repeated[key][first])
                    checks[first] = verify_branch(env, model, pre, archive, base, stats, old, seen[:, 1],
                                                  first, stage["log"], data)
                    rows.update({k:x for k,x in data.items() if k not in ("prefix", "live")})
                    prefixes[first] = data["prefix"]
                    print("Rebuilt temporal response", key, first, flush=True)
            drop_check(prefixes["ring"], prefixes["drop"])
            paired = previous["batches"][key]
            summary = replay.summarize(task, rows, ARMS)
            check(paired["starts"]==base["starts"] and all(summary["direct"][k]==paired["summary"]["direct"][k]
                  for k in ("hits", "stops", "delivered")), "Not the previous Direct control")
            # Load the certified actual ordinary adjoint sequence with no model refit.
            before = manifest["batches"][key]["none"]
            prior = replay.read_case(old_root[1]/key/"none", before)["adjoint"]
            ref_row = paired["summary"]["adjoint"]
            check(digest(prior["sent"])==ref_row["delivered"] and prior["hits"].tolist()==ref_row["hits"]
                  and prior["stops"].tolist()==ref_row["stops"], "Missing paired adjoint")
            joint = replay.common(rows["ring"], prior, task)
            report["batches"][key] = dict(checks=checks, summary=summary, starts=base["starts"],
                                           ring_minus_adjoint=joint)
            del model, rows, data
            torch.cuda.empty_cache()
    check(sha(source)==report["source"] and report["batches"].keys()==book["batches"].keys()
          and spec==trial.design(gpu, scope, pilot), "Incomplete replay or changed code")
    if not pilot:
        path = folder/"outcomes.json"
        clips.save(path, report, args.verify)
        if args.verify:
            clips.save(folder/"outcomes.verified.json", dict(record=sha(path)), False)
    print("Verified independent response", scope, len(report["batches"]), len(ARMS), flush=True)


if __name__ == "__main__":
    audit(trial.options(__doc__))
