"""Collect or replay Guarded A's exact proposal set on disjoint development starts.

The released planner owns the search, elite updates and all world-model
calls. Replace only the final decision at the second solve. The unmodified
comparison does not install any candidate or cost hooks.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_reset as reset
from experiments.mqr_jepa_intact_world import close_world
from mqr.jepa.intact_guarded import choose, MODES


def source_hashes() -> dict:
    return {**e1.runtime_hashes(), "guarded":e1.sha256_file(e1.REFERENCE/"abcd_solvers.py"),
            "config":e1.sha256_file(e1.REFERENCE/"config/eval/solver/guarded_a.yaml"),
            "collector":e1.sha256_file(Path(__file__)), "reset":reset.implementation(),
            "scorer":e1.sha256_file(ROOT/"mqr/jepa/intact_guarded.py")}


def key(task: str, seed: int, draw: int, mode: str) -> str:
    return f"dev-{task}-s{seed}-e{draw}-{mode}"


class Collector:
    """Read the candidates already scored. Only second-solve pools are persisted."""

    def __init__(self, mode: str):
        self.mode = mode
        self.first = None
        self.arrays = {}
        self.steps = []

    def solve(self, solver, solve, live: list[int], *args, **kwargs):
        if solver.batch_size != 1 or len(self.steps) >= 2 or not live:
            raise ValueError("Expected upstream Guarded A, one slot per search")
        original_score = solver._score
        criterion = solver.model.criterion
        partial, choices = [], []
        pending = []

        def observe(info):
            cost = criterion(info)
            check(not pending, "Duplicated cost callback")
            pending.append((info["predicted_emb"][0].detach(), info["goal_emb"][0].detach()))
            return cost

        def record(info, candidates):
            costs = original_score(info, candidates)
            check(len(pending) == 1 and candidates.shape[:2] == (1, (128,128,128,1)[len(partial)]),
                  "Noncanonical candidate sequence")
            predictions, goal = pending.pop()
            partial.append((candidates[0].detach(), costs[0].detach(), predictions, goal))
            if len(partial) == 4:
                slot = live[len(choices)]
                item = self.select(slot, partial)
                choices.append(item)
                partial.clear()
            return costs

        with patch.object(solver, "_score", record), patch.object(solver.model, "criterion", observe):
            result = solve(*args, **kwargs)
        check(len(choices) == len(live) and not partial and not pending, "Incomplete recorded solving")
        original = result["actions"]
        check(original.device.type == "cpu" and
              np.array_equal(original.numpy(), np.stack([v["original"] for v in choices])),
              "Original Guarded A selected a different plan")
        check(np.array_equal(result["costs"], [v["cost"] for v in choices]), "Different winning costs")
        chosen = torch.as_tensor(np.stack([v["action"] for v in choices]))
        if self.first is None:
            check(live == list(range(len(live))) and torch.equal(chosen, original), "Earlier intervention")
            self.first = np.stack([v["path"] for v in choices])
            self.arrays["first_path"] = self.first
            self.arrays["goals"] = np.stack([v["goal"] for v in choices])
            self.arrays["initial_actions"] = original.numpy().copy()
        else:
            self.arrays["live"] = np.asarray(live, dtype=np.int64)
        self.steps.append({"slots":list(live), "original":e1.array_digest(original),
                           "selected":e1.array_digest(chosen), "decisions":[v["log"] for v in choices]})
        if torch.equal(chosen, original):
            return result
        # The upstream cost describes its global best. This new selection has
        # a different objective and is explicitly logged, not fed to CEM.
        return {**result, "actions":chosen, "mean":[chosen]}

    def select(self, slot: int, entries: list) -> dict:
        """Choose a trajectory without any environment data other than its own image embeddings."""
        for e in entries[1:]:
            check(torch.equal(e[3], entries[0][3]), "Changed goal inside a solve")
        act, cost, forecasts = (torch.cat([s[j] for s in entries]).cpu().numpy() for j in range(3))
        goal = entries[0][3].cpu().numpy().copy()
        check(forecasts.shape == (385, 6, 192) and goal.shape == (192,)
              and act.shape[:2] == (385, 5) and cost.shape == (385,)
              and np.array_equal(act[0], act[128]) and np.array_equal(act[0], act[256]),
              "Unexpected released solver shapes or references")
        original = index = int(cost.argmin())
        if self.first is not None:
            check(np.allclose(goal, self.arrays["goals"][slot], atol=1e-4, rtol=1e-4), "Changed target")
            index = choose(self.first[slot], goal, forecasts, cost, self.mode)
            for name, value in (("actions",act), ("paths",forecasts), ("costs",cost), ("goal",goal)):
                self.arrays[f"{slot}_{name}"] = value
        log = {"slot":slot, "winner":original, "choice":index, "actions":e1.array_digest(act),
               "costs":e1.array_digest(cost), "paths":e1.array_digest(forecasts),
               "goal":e1.array_digest(goal), "nominal_cost":float(cost[original]),
               "chosen_nominal_cost":float(cost[index]), "selected":e1.array_digest(act[index])}
        return {"original":act[original].copy(), "cost":float(cost[original]), "goal":goal,
                "action":act[index].copy(), "path":forecasts[index].copy(), "log":log}


def history_class(upstream, trace: dict, collector: Collector | None):
    parent = e1.instrumented_history(upstream, None, trace)

    class History(parent):
        def __init__(self, policy, initial_history):
            solver = policy.solver
            if collector is not None:
                original = solver.solve

                def wrapped(*args, **kwargs):
                    return collector.solve(solver, original, self.live, *args, **kwargs)
                solver.solve = wrapped
            super().__init__(policy, initial_history)
            scaler = policy.process["action"].scaler
            trace["primitive_mean_scale"] = np.stack([scaler.mean_, scaler.scale_]).tolist()

    return History


def evaluate(upstream, home: Path, out: Path, task: str, seed: int, draw: int,
             mode: str, count: int, gpu: str) -> None:
    """Run nominal development only. Preserve an unmodified upstream control per draw."""
    from contextlib import nullcontext
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    if (task not in ("pusht","tworoom") or mode not in ("plain", *MODES) or not 1 <= count <= 100
            or seed not in e1.TRAINING_SEEDS or draw in e1.CANONICAL_SEEDS):
        raise ValueError("Guarded A study only admits separate development draws")
    manifest, reserved = e1.partitions(home, task, "pusht_expert_train" if task == "pusht" else task, count)
    policy = e1.checkpoint(home, task, seed)
    tag = key(task, seed, draw, mode)
    dest = out/(tag+".json")
    arrays = home/"cache/guarded"/out.name/(tag+".npz")
    check(not dest.exists() and not arrays.exists(), "Do not overwrite a previous run")
    out.mkdir(exist_ok=True, parents=True)
    sidecar = home/"cache/upstream"/out.name/(tag+".txt")
    before = source_hashes()
    with initialize_config_dir(version_base=None, config_dir=str(e1.REFERENCE/"config/eval")):
        cfg = compose(config_name=task, overrides=[
            "solver=guarded_a", f"seed={draw}", f"policy={policy}", f"cache_dir={home}",
            f"eval.num_eval={count}", "eval.protocol=official", "eval.inference_mode=guarded_a",
            "++eval.save_video=false", "sdpa_backend=math", f"output.filename={sidecar}"])
    OmegaConf.update(cfg, "eval.episode_manifest", str(manifest), force_add=True)
    OmegaConf.update(cfg, "eval.episode_split", "test", force_add=True)
    check((cfg.plan_config.horizon, cfg.plan_config.receding_horizon, cfg.plan_config.action_block,
           cfg.eval.goal_offset_steps, cfg.eval.eval_budget) == (5,5,5,25,50), "Different horizon")
    trace, worlds = {}, []
    collector = None if mode == "plain" else Collector(mode)
    history = history_class(upstream.StatefulActionHistoryPolicy, trace, collector)
    cls = upstream.swm.World

    def world(*args, **kwargs):
        env = cls(*args, **kwargs)
        worlds.append(env)
        return env

    pairing = reset.common_prefix(cls, draw) if task == "pusht" else nullcontext()
    started = time.time_ns()
    try:
        with pairing as receipt, patch.object(upstream, "StatefulActionHistoryPolicy", history), \
                patch.object(upstream.swm, "World", world):
            upstream.run.__wrapped__(cfg)
    finally:
        for env in worlds:
            close_world(env)
    finished = time.time_ns()
    data = read(sidecar.with_suffix(".txt.json"))
    timing = data["metrics"]["solver_timing"]
    starts = list(map(list, zip(data["eval_episodes"], data["eval_start_steps"])))
    seen = {i for pairs in reserved.values() for i,_ in pairs}
    check(len(starts) == count and not any(i in seen for i,_ in starts), "Reserved episode in development")
    success = list(map(int, data["metrics"]["episode_successes"]))
    active = sum(len(t["slots"]) for t in trace["solver_calls"])
    check(len(success) == count and timing["candidate_action_sequences_sum"] == 384*active
          and timing["candidate_action_steps_sum"] == 1920*active
          and timing["final_mean_rescored_sequences_sum"] == active
          and timing["get_cost_calls_sum"] == 4*active, "Guarded A budget changed")
    trace["executed"] = e1.packed_array(np.stack(trace.pop("_executed")))
    config = OmegaConf.to_container(cfg, resolve=True)
    config.pop("output")
    record = dict(task=task, split="dev", train_seed=seed, eval_seed=draw, mode=mode, n_eval=count,
                  starts=starts, episode_successes=success, successes=sum(success), actuator="nominal",
                  rollout_started_ns=started, rollout_finished_ns=finished, trace=trace,
                  environment_seeds=data["metrics"].get("seeds"), manifest_sha256=e1.sha256_file(manifest),
                  evaluation_config=config, contract=data["evaluation_contract"], sdpa=data["sdpa"],
                  checkpoint=data["checkpoint_audit"], action_history=data["action_history_protocol"],
                  physical_gpu_uuid=gpu, torch=str(torch.__version__), source=before, timing=timing,
                  runtime_source=data["runtime_source_sha256"], eval_seconds=data["eval_total_time"])
    if receipt is not None:
        record["paired_reset"] = receipt
        reset.validate(record)
    if mode != "plain":
        plain = read(out/(key(task, seed, draw, "plain")+".json"))
        reset.validate(record, plain.get("paired_reset"))
        check(plain["trace"]["module_inputs"] == trace["module_inputs"]
              and plain["trace"]["solver_calls"][0] == trace["solver_calls"][0]
              and plain["trace"]["first_plan_executed_sha256"] == trace["first_plan_executed_sha256"],
              "Different model budget or earlier intervention")
        record["selection"] = collector.steps
        record["array_digests"] = {k:e1.array_digest(v) for k,v in collector.arrays.items()}
        if mode == "baseline":
            check(trace["solver_calls"] == plain["trace"]["solver_calls"]
                  and trace["all_actions_sha256"] == plain["trace"]["all_actions_sha256"]
                  and trace["live_steps"] == plain["trace"]["live_steps"]
                  and success == plain["episode_successes"], "Observation changed baseline")
            arrays.parent.mkdir(parents=True, exist_ok=True)
            with arrays.open("xb") as f:
                np.savez(f, **collector.arrays)
            record["cache"] = str(arrays.relative_to(home))
        else:
            old = read(out/(key(task, seed, draw, "baseline")+".json"))
            check(record["array_digests"] == old["array_digests"], "Different candidates or predictions")
    check(before == source_hashes(), "Code changed during run")
    e1.write_json(dest, record)
    print("RESULT", tag, sum(success), "/", count, active-count, "replanned", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("pusht","tworoom"), default="pusht")
    p.add_argument("--n-dev", type=int, default=100)
    p.add_argument("--weights", type=int, nargs="+", default=[3072])
    p.add_argument("--draws", type=int, nargs="+", default=[32171])
    p.add_argument("--modes", choices=("plain", *MODES), nargs="+", default=["plain","baseline"])
    p.add_argument("--home", type=Path, default=e1.DEFAULT_HOME)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    home = args.home.resolve()
    os.environ.update(STABLEWM_HOME=str(home), HF_HUB_OFFLINE="1", SDL_VIDEODRIVER="dummy")
    gpu = e1.bind_gpu()
    upstream = importlib.import_module("eval")
    check(Path(upstream.__file__).resolve() == e1.REFERENCE/"eval.py", "Unexpected evaluator")
    for seed in args.weights:
        for draw in args.draws:
            for mode in args.modes:
                evaluate(upstream, home, args.out.resolve(), args.task, seed, draw, mode, args.n_dev, gpu)
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
