"""Instrument the released INTACT Direct planner for one real online feedback update.

Hooks only retain the nominal blocks, latent history and the predictor graph.
The upstream planner still computes all actor and encoder outputs. Only its
second returned plan may change, and only after its fifth prediction.
"""
from __future__ import annotations

from contextlib import nullcontext
import gc
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, executed
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_consistency as measure
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_reset as reset
from experiments import mqr_jepa_reacher_native as native
from experiments.mqr_jepa_intact_world import CubeScheduler, close_world
from mqr.jepa import orthogonal_innovation as method


class HistoryRows:
    """Only the primitive width is required by the upstream history builder."""
    def __init__(self, dataset, width: int):
        self.dataset = dataset
        self.width = width

    def get_col_data(self, name: str) -> np.ndarray:
        check(name == "action", "Unexpected history request")
        return np.empty((0, self.width), dtype=np.float32)

    def load_chunk(self, *args):
        return self.dataset.load_chunk(*args)


class Capture:
    """Preserve actor semantics while recording one causal solve and optional predictor VJP."""

    def __init__(self, model: torch.nn.Module, backward: bool):
        self.plan = model.get_action
        self.model = model
        self.intent = model.goal_intent
        self.predict = model.rollout_one_step
        self.backward = backward
        self.z = self.goal = self.y = self.a = None
        self.leaves = []

    def goal_intent(self, z, goal, remaining):
        check(len(self.leaves) == 5-remaining, "Unexpected actor schedule")
        if remaining == 5:
            self.z, self.goal = z, goal
        return self.intent(z, goal, remaining)

    def rollout(self, z, u, a, history_size):
        # Original get_action is in inference mode. Keep only the predictor
        # graph live. The next actor receives detached (numerically identical) inputs.
        if not self.backward:
            self.leaves.append(u)
            self.y, self.a = self.predict(z, u, a, history_size)
            return self.y, self.a
        with torch.inference_mode(False), torch.enable_grad():
            if not self.leaves:
                self.y, self.a = z.detach().clone(), a.detach().clone()
            leaf = u.detach().clone().requires_grad_()
            self.leaves.append(leaf)
            self.y, self.a = self.predict(self.y, leaf, self.a, history_size)
            return self.y.detach(), self.a.detach()

    def __call__(self, *args, **kwargs) -> tuple:
        with patch.object(self.model, "goal_intent", self.goal_intent), \
                patch.object(self.model, "rollout_one_step", self.rollout):
            nominal = self.plan(*args, **kwargs)
        check(len(self.leaves) == 5 and self.y.shape[1] == 6 and self.z is not None,
              "Missing actor or prediction")
        with torch.inference_mode(False), torch.set_grad_enabled(self.backward):
            cmd = torch.stack(self.leaves, 1)
            check(torch.equal(nominal, cmd) and torch.equal(self.y[:, 0], self.z),
                  "Intercepted a different plan")
            path = method.Path(self.z.detach().clone(), self.y[:, 1:], cmd)
            return path, self.goal.detach().clone(), nominal


def pack(x: torch.Tensor) -> dict:
    return e1.packed_array(x.detach().cpu().numpy())


def details(revision: method.Revision) -> dict:
    return dict(beta=revision.beta.tolist(), factor=revision.factor.tolist(),
                loss=pack(revision.loss), gradient=pack(revision.gradient), step=pack(revision.step),
                actions=pack(revision.actions))


def policy_class(upstream, trace: dict):
    parent = e1.instrumented_history(upstream, None, trace)

    class Live(parent):
        def __init__(self, policy, initial_history):
            super().__init__(policy, initial_history)
            self.support = None
            trace["updates"] = []
            model = policy.solver.model
            original = model.get_action
            check(not model.training and not any(p.requires_grad for p in model.parameters()),
                  "Expected the frozen evaluation model")

            def adjust(*args, **kwargs):
                second = self.t == 25
                check(self.t in (0,25) and len(trace["updates"]) == int(second)
                      and bool(self.live) and second == (self.support is not None)
                      and (second or self.live == list(range(len(initial_history)))),
                      "Unexpected plan or state leakage")
                if second:
                    actual = np.stack(trace["_executed"][-5:], 1)[self.live]
                    check(np.array_equal(actual, self.history[self.live]), "History is not the issued prefix")
                torch.cuda.synchronize()
                begin = time.perf_counter()
                # Avoid a second get_action hook by binding directly to the original method.
                capture = Capture(model, second)
                capture.plan = original
                path, goal, nominal = capture(*args, **kwargs)
                torch.cuda.synchronize()
                after_plan = time.perf_counter()
                with torch.inference_mode(False), torch.set_grad_enabled(second):
                    if second:
                        update = method.revise(self.support, self.live, path, goal, capture.leaves)
                        self.support = None
                        output = update.actions
                    else:
                        self.support = method.remember(path)
                        output = nominal
                torch.cuda.synchronize()
                end = time.perf_counter()
                # Logs never feed the action law and are outside the measured solve.
                seen = torch.cat((path.start[:, None], goal[:, None], path.prediction.detach()), 1)
                audit = dict(slots=list(self.live), seen=pack(seen), nominal=pack(nominal),
                             bytes=0 if second else self.support.nbytes,
                             updates=len(self.live) if second else 0, backward=int(second))
                if second:
                    audit.update(details(update))
                trace["updates"].append(audit)
                trace.setdefault("_timing", []).append(dict(plan_ms=(after_plan-begin)*1000.,
                                                            feedback_ms=(end-after_plan)*1000.))
                return output

            self.adjust = adjust

        def get_action(self, *args, **kwargs):
            with patch.object(self.policy.solver.model, "get_action", self.adjust):
                return super().get_action(*args, **kwargs)

    return Live


def validate(record: dict, base: dict, identity: dict | None) -> None:
    """Check release, prefixes, solver input and each delivered command against the upstream queue."""
    from analysis.mqr_jepa_arrival_live import unpack_array

    t, old = record["trace"], base["trace"]
    check(all(record[k] == base[k] for k in ("starts", "n_eval", "task", "train_seed", "eval_seed"))
          and all(t[k] == old[k] for k in ("initial_history_sha256", "action_statistics_sha256",
                                            "module_inputs", "first_plan_executed_sha256"))
          and len(t["solver_calls"]) == len(t["updates"]) == len(old["solver_calls"])
          and len(record["physical"]) == len(record["episode_successes"]) == record["n_eval"]
          and len(t["live_steps"]) == record["n_eval"], "Changed solver, batch, or first decision")
    reset.validate(record, base.get("paired_reset"))
    scales = np.asarray(record["scale"])
    check(digest(scales) == t["action_statistics_sha256"], "Normalization drift")
    prior, issued = executed(base), executed(record)
    stops = np.asarray(t["live_steps"])
    check(np.isin(record["episode_successes"], [True, False]).all()
          and 1 <= len(issued) <= 50 and (stops > 0).all() and (stops <= len(issued)).all()
          and (np.asarray(record["episode_successes"],bool) | (stops == 50)).all()
          and np.array_equal(stops.clip(max=36), np.minimum(old["live_steps"],36)), "Wrong first hit")
    for i, (a, b, log) in enumerate(zip(old["solver_calls"], t["solver_calls"], t["updates"], strict=True)):
        slots = np.flatnonzero(stops > 25*i).tolist()
        nominal = unpack_array(log["nominal"])
        raw = unpack_array(log["actions"]) if i else nominal
        cmd = inverse_transform(raw, scales)
        check(a["slots"] == b["slots"] == log["slots"] == slots and a["inputs"] == b["inputs"]
              and a["step"] == b["step"] == 25*i and log["backward"] == i and log["updates"] == i*len(slots)
              and digest(nominal) == a["plan_sha256"] and list(map(digest, nominal)) == a["per_slot_sha256"]
              and digest(raw) == b["plan_sha256"] and list(map(digest, raw)) == b["per_slot_sha256"]
              and raw[:, :2].tobytes() == nominal[:, :2].tobytes(), "Solver or nominal plan changed")
        if identity is not None:
            check(log["seen"]["sha256"] == identity["trace"]["identity_latents"][i]["sha256"],
                  "Different nominal JEPA forecasts")
        for j, s in enumerate(slots):
            k = min(25, int(stops[s])-25*i)
            check(np.array_equal(issued[25*i:25*i+k,s], cmd[j,:k]), "Undelivered plan")
    for slot, stop in enumerate(stops):
        n = min(stop, 35)
        check(prior[:n,slot].tobytes() == issued[:n,slot].tobytes(), "Unprotected prefix")
        other = old["live_steps"][slot]
        if np.array_equal(prior[:min(other,stop),slot], issued[:min(other,stop),slot]):
            check(other == stop and bool(base["episode_successes"][slot]) == bool(record["episode_successes"][slot]),
                  "Same delivered commands led to a different hit")


def evaluate(evaluator, model, base: dict, scaler, workers: int, nvidia: bool) -> tuple:
    """Run the real SWM environment and return the policy record separately from wall time."""
    from hydra import compose, initialize_config_dir, utils
    from omegaconf import OmegaConf
    from sdpa_policy import sdpa_kernel_context

    task, w, draw = (base[k] for k in ("task","train_seed","eval_seed"))
    home = e1.DEFAULT_HOME
    checkpoint = e1.checkpoint(home, task, w)
    with initialize_config_dir(version_base=None, config_dir=str(e1.REFERENCE/"config/eval")):
        cfg = compose(config_name=task, overrides=[
            "solver=direct", f"seed={draw}", f"policy={checkpoint}", f"cache_dir={home}",
            "eval.num_eval=100", "eval.protocol=official", "eval.inference_mode=direct",
            "++eval.save_video=false", "sdpa_backend=math"])
    evaluator.validate_evaluation_contract(cfg)
    cfg.world.max_episode_steps = 2*cfg.eval.eval_budget
    check((cfg.plan_config.horizon, cfg.plan_config.receding_horizon, cfg.plan_config.action_block,
           cfg.eval.goal_offset_steps, cfg.eval.eval_budget, cfg.eval.dataset_name) ==
          (5,5,5,25,50,TASKS[task]) and base["n_eval"] == 100 and
          cfg.world == base["evaluation_config"]["world"] and (not nvidia or task == "reacher")
          and 1 <= workers <= 16 and (workers == 1 or task == "cube"),
          "Changed evaluator setup")
    episodes, starts = map(list, zip(*base["starts"]))
    swm = evaluator.swm
    dataset = swm.data.HDF5Dataset(cfg.eval.dataset_name, keys_to_cache=[], cache_dir=home)
    trace, physical = {}, []
    width = 5 if task == "cube" else 2
    world = swm.World(**cfg.world, image_shape=(224,224))
    scheduler = None
    try:
        if workers > 1:
            scheduler = CubeScheduler(world.envs, workers)
        history = evaluator.build_initial_history(HistoryRows(dataset, width), episodes, starts, 5)
        check(digest(history) == base["trace"]["initial_history_sha256"], "Changed previous commands")
        process = {"action":evaluator.BlockStandardScaler(scaler)}
        transform = {key:evaluator.img_transform(cfg) for key in ("pixels","goal")}
        model.interpolate_pos_encoding = True
        solver = utils.instantiate(cfg.solver, model=model)
        policy = swm.policy.WorldModelPolicy(solver=solver, config=swm.PlanConfig(**cfg.plan_config),
                                             process=process, transform=transform)
        live = policy_class(evaluator.StatefulActionHistoryPolicy, trace)
        world.set_policy(live(policy, history))
        renderer = native.renderer() if nvidia else nullcontext()
        common = reset.common_prefix(swm.World, draw) if task == "pusht" else nullcontext()
        with renderer as camera, common as start, measure.observe(swm.World, task, physical), \
                sdpa_kernel_context("math"):
            metrics = world.evaluate(dataset=dataset, start_steps=starts, goal_offset=cfg.eval.goal_offset_steps,
                                     eval_budget=cfg.eval.eval_budget, episodes_idx=episodes,
                                     callables=OmegaConf.to_container(cfg.eval.callables, resolve=True), video=None)
        calls = len(trace["updates"])
        check(metrics.get("seeds") is None and base["environment_seeds"] is None,
              "The reference unexpectedly supplied per-episode reset seeds")
        timing = solver.timing_summary()
        check(timing["num_solves"] == calls and timing["forward_calls_sum"] == 5*calls
              and all(timing[k+"_sum"] == 0. for k in ("candidate_action_sequences","get_cost_calls",
                        "candidate_action_steps","final_mean_rescored_sequences")), "Wrong solver cost")
    finally:
        if scheduler is not None:
            scheduler.close()
        close_world(world)
        if dataset.h5_file is not None:
            dataset.h5_file.close()
    trace["executed"] = e1.packed_array(np.stack(trace.pop("_executed")))
    row = dict(task=task, n_eval=len(starts), eval_seed=draw, train_seed=w, starts=base["starts"],
               scale=np.stack((scaler.mean_, scaler.scale_)).tolist(), trace=trace, physical=physical,
               episode_successes=np.asarray(metrics["episode_successes"]).tolist(), camera=camera)
    if task == "pusht":
        row.update(paired_reset=start)
    gc.collect()
    return row, trace.pop("_timing")
