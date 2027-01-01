"""Released E1 Reacher panel, native paired control and delayed online feedback."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analysis.mqr_jepa_intact_audit import check, digest, executed, read
from experiments import mqr_jepa_temporal_replan as fork
from mqr.jepa.skills07_intact import ARMS, Calibration, RegionalCalibration

e1, native = fork.e1, fork.prior
OUT = Path(__file__).resolve().parents[1] / "analysis/skill_checkpoints/intact07/reacher.json"


def history(f, starts: list) -> np.ndarray:
    """Causal rows [t-5,t), padded with raw zeros before the episode."""
    rows = np.zeros((len(starts), 5, 2), np.float32)
    for j, (ep, step) in enumerate(starts):
        begin = int(f["ep_offset"][ep])
        if step:
            rows[j, -min(step, 5):] = np.nan_to_num(f["action"][begin+max(0, step-5):begin+step])
    return rows


def summary(facts: dict) -> dict:
    rows = {}
    for name, arm in facts.items():
        comparisons = {}
        for ref, other in facts.items():
            a, b = arm["hits"], other["hits"]
            both = np.arange(50)[None] < np.minimum(arm["stops"], other["stops"])[:, None]
            ch = (arm["sent"] != other["sent"]).any(2) & both
            check(not ch[:, :25].any(), "First 25 actions changed")
            comparisons[ref] = dict(saved=int((a & ~b).sum()), lost=int((b & ~a).sum()),
                                    changed=int(ch.any(1).sum()))
        rows[name] = dict(success=int(arm["hits"].sum()), steps=int(arm["stops"].sum()),
                          paired=comparisons, digest={k:digest(v) for k,v in arm.items()})
    return rows


def cell(model, env, f, pre, stats: np.ndarray, feedback: Calibration, w: int,
         draw: int, starts: list, reference: Path | None,
         regional: RegionalCalibration | None = None) -> dict:
    """Use live RGB only for the second solve. State stays in the simulator."""
    past = history(f, starts)
    goal, rgb = (fork.frames(f, starts, offset) for offset in (25, 0))
    first, log, *_ = fork.observed(model, fork.input_batch(pre, rgb, goal, past), False)
    actions = fork.inverse_transform(first["nominal"], stats)
    live, images, hits, stops, paths = [], [], [], [], []
    for j, start in enumerate(starts):
        pair = native.initial("reacher", f, start)
        ok, positions = native.execute(env, "reacher", pair, draw, j, actions[j])
        hits.append(ok)
        stops.append(len(positions))
        paths.append(np.pad(positions, ((0, 25-len(positions)), (0, 0)), mode="edge"))
        if not ok:
            check(len(positions) == 25, "Unexpected prefix length")
            images.append(env.render().copy())
            live.append(j)
    check(bool(live), "This registered panel has two solves per batch")
    prefix = dict(hits=np.array(hits), stops=np.array(stops), positions=np.stack(paths))
    query = fork.input_batch(pre, np.stack(images), goal[live], actions[live, -5:].copy())
    second, after, *_ = fork.observed(model, query, False)
    before = feedback.count
    plans, errors = feedback.propose({k:v[live] for k,v in first.items()}, second)
    if before == 0:
        check(all(np.array_equal(plans["frozen"], plans[k]) for k in ARMS[2:]), "First batch leaked")
    if regional is not None:
        local = regional.propose({k:v[live] for k,v in first.items()}, second)
        if regional.discovery.batch < 2:
            check(all(np.array_equal(plans["frozen"], p) for p in local.values()), "Early admission")
        plans.update(local)
    context = dict(task="reacher", eval_seed=draw, starts=starts)
    facts = {k:fork.complete(env, f, context, stats, prefix, live, actions, plans[k]) for k in plans}
    feedback.commit()
    auxiliary = {} if regional is None else dict(admission=regional.commit())
    # Compare against the original SWM World *after* all plans and updates are sealed.
    if reference is not None:
        stem = reference / f"official-reacher-s{w}-e{draw}-direct.json"
        direct = read(stem)
        trace = direct["trace"]
        check(direct["starts"] == [list(p) for p in starts]
              and (direct["train_seed"], direct["eval_seed"], direct["task"]) == (w, draw, "reacher")
              and trace["solver_calls"][0]["inputs"] == log["inputs"]
              and trace["solver_calls"][0]["plan_sha256"] == digest(first["nominal"])
              and trace["initial_history_sha256"] == digest(past)
              and trace["action_statistics_sha256"] == digest(stats), "Changed initial E1 inputs")
        identity = read(stem.with_name(stem.name.replace("direct", "identity")))
        latents = identity["trace"]["identity_latents"]
        check(latents[0]["sha256"] == digest(first["seen"]), "Changed initial predictions")
        fork.check_direct(direct, latents[1], live, second, after, facts["direct"])
    return dict(**auxiliary, weight=w, draw=draw, starts=digest(np.asarray(starts)), prior_samples=before,
                survivors=len(live), errors=errors, methods=summary(facts),
                inputs=[log["inputs"], after["inputs"]], paths=[digest(x["seen"]) for x in (first, second)],
                plans=[digest(x["nominal"]) for x in (first, second)])


def panel(rows: list) -> dict:
    check([(v["weight"], v["draw"]) for v in rows] ==
          [(w, d) for w in e1.TRAINING_SEEDS for d in e1.CANONICAL_SEEDS], "Missing E1 cells")
    aggregate = {}
    for method in rows[0]["methods"]:
        seq = [v["methods"][method] for v in rows]
        by_weight = [sum(v["success"] for v in seq[i:i+3]) for i in (0, 3, 6)]
        total = sum(by_weight)
        aggregate[method] = dict(by_weight=by_weight, success=total, steps=sum(v["steps"] for v in seq),
                                  paired={k:{j:sum(v["paired"][k][j] for v in seq)
                                             for j in ("saved", "lost", "changed")} for k in rows[0]["methods"]})
    for name, arm in aggregate.items():
        for k, pair in arm["paired"].items():
            check(arm["success"]-aggregate[k]["success"] == pair["saved"]-pair["lost"],
                  f"Mismatched paired counts for {name}")
    return aggregate


def run(reference: Path | None, continual: bool = False) -> dict:
    gpu = e1.bind_gpu()
    egl = fork.kernel.live.native.backend.nvidia_card()
    import cv2
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context
    cv2.setNumThreads(1)
    check(Path(evaluator.__file__).resolve() == e1.REFERENCE / "eval.py", "Wrong INTACT evaluator")
    rows, weights = [], {}
    with h5py.File(e1.DEFAULT_HOME/"datasets/reacher.h5", "r", swmr=True) as f, \
            sdpa_kernel_context("math"), native.simulator("reacher") as env:
        ep, step = f["ep_idx"][:], f["step_idx"][:]
        draws = {k:e1.canonical_pairs(ep, step, k) for k in e1.CANONICAL_SEEDS}
        sc = fork.kernel.normalization("reacher", f, False)
        stats = np.stack([sc.mean_, sc.scale_])
        pre = fork.processor(evaluator, stats)
        for w in e1.TRAINING_SEEDS:
            feedback = Calibration()
            regional = RegionalCalibration() if continual else None
            with fork.kernel.load_model(evaluator, "reacher", w) as model:
                weights[str(w)] = e1.sha256_file(e1.DEFAULT_HOME / "checkpoints" /
                                                 e1.checkpoint(e1.DEFAULT_HOME, "reacher", w))
                for d, starts in draws.items():
                    row = cell(model, env, f, pre, stats, feedback, w, d, starts, reference, regional)
                    rows.append(row)
                    print("Completed", w, d, len(starts), flush=True)
    return dict(task="reacher", draws=list(draws), weights=weights, gpu=gpu, egl=egl,
                solver="Direct", budget=50, goal_offset=25, action_block=5, horizon=5,
                episodes=len({e for pairs in draws.values() for e, _ in pairs}),
                unique_starts=len({p for pairs in draws.values() for p in pairs}),
                upstream={k:v for k,v in e1.runtime_hashes().items() if k.endswith(".py")},
                totals=panel(rows), cells=rows)


def check_prior(record: dict, prior: dict) -> None:
    """Recheck every original method, including all its command and state digests."""
    from copy import deepcopy
    original = deepcopy(record)
    for row in original["cells"]:
        row.pop("admission")
    for group in [original["totals"], *(r["methods"] for r in original["cells"])]:
        for k in RegionalCalibration.arms:
            group.pop(k)
        for arm in group.values():
            for k in RegionalCalibration.arms:
                arm["paired"].pop(k)
    check(original == prior, "Earlier five-arm comparison changed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-world", action="store_true", help="Require local archived E1 World traces")
    parser.add_argument("--continual", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.out is None:
        args.out = OUT.with_name("continual.json") if args.continual else OUT
    record = run(fork.kernel.REFERENCE["nvidia"] if args.compare_world else None, args.continual)
    if args.continual:
        check_prior(record, read(OUT))
    if args.verify:
        check(read(args.out) == record, "Changed E1 replay")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as stream:
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print("Verified" if args.verify else "Saved", args.out)


if __name__ == "__main__":
    main()
