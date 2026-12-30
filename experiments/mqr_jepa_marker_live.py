"""Run one marker policy through the released Direct solver, SWM queues and World.

The command-line entry point only accepts the old 100-slot development batches.
Public evaluations require a separate, explicitly bound protocol and runner.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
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
from experiments import mqr_jepa_temporal_world as source
from mqr.jepa.marker_runtime import MarkerRuntime, marker

live, e1, fork, base = source.live, source.e1, source.fork, source.live.base


def policy_class(upstream, trace: dict, mode: str = "ring") -> type:
    """Leave the upstream standardized actions unchanged, monitor live physical requests."""
    parent = e1.instrumented_history(upstream, None, trace)
    trace["updates"], trace["_timing"] = [], []

    class Session(parent):
        def __init__(self, policy, initial_history):
            super().__init__(policy, initial_history)
            model = policy.solver.model
            check(not model.training and not any(p.requires_grad for p in model.parameters()),
                  "Expected frozen Direct weights")
            scaler = policy.process["action"].scaler
            self.queue = MarkerRuntime(np.stack((scaler.mean_, scaler.scale_)), len(initial_history), mode)
            original, take = model.get_action, policy.get_action
            self.raw = None

            @torch.inference_mode()
            def observe(*args, **kwargs):
                slots = self.live
                step = self.t
                check(step in (0, 25) and step == 25*len(trace["updates"])
                      and slots and self.queue.time == step and self.raw is not None, "Unscheduled observation")
                if step == 25:
                    sent = np.stack(trace["_executed"][20:25], 1)[slots]
                    check(np.array_equal(sent, self.history[slots]), "History diverged from actual requests")
                torch.cuda.synchronize()
                begin = time.perf_counter_ns()
                capture = base.Capture(model, False)
                capture.plan = original
                path, target, nominal = capture(*args, **kwargs)
                torch.cuda.synchronize()
                after = time.perf_counter_ns()
                x, g = (item[slots, -1] for item in self.raw)
                adjustment = self.queue.plan(slots, path, self.history[slots], x, g)
                torch.cuda.synchronize()
                stop = time.perf_counter_ns()
                log = dict(slots=list(slots), mode=mode, storage=self.queue.storage(),
                           images=dict(pixels=digest(x), goal=digest(g)), history=digest(self.history[slots]),
                           nominal=base.pack(nominal), update=None,
                           seen=base.pack(torch.cat((path.start[:, None], target[:, None], path.prediction), 1)))
                if adjustment is not None:
                    log["update"] = {key:base.pack(v) for key, v in adjustment._asdict().items()}
                trace["updates"].append(log)
                trace["_timing"].append(dict(direct_ms=(after-begin)*1.e-6,
                                               marker_ms=(stop-after)*1.e-6, fifo_ns=[]))
                return nominal

            def deliver(*args, **kwargs):
                actual = take(*args, **kwargs)
                start = time.perf_counter_ns()
                adjusted = self.queue.send(actual, self.live)
                trace["_timing"][-1]["fifo_ns"].append(time.perf_counter_ns()-start)
                return adjusted

            self.observe = observe
            policy.get_action = deliver

        def get_action(self, info_dict, **kwargs):
            check(self.queue.time == self.t, "Queue step disagrees with the environment")
            if self.t in (0, 25):
                self.raw = tuple(np.asarray(info_dict[k]) for k in ("pixels", "goal"))
                check(all(x.shape == (len(self.history), 1, 224, 224, 3) and x.dtype == np.uint8
                          for x in self.raw), "Unexpected live RGB dimensions")
            try:
                with patch.object(self.policy.solver.model, "get_action", self.observe):
                    return super().get_action(info_dict, **kwargs)
            finally:
                self.raw = None

    return Session


def evaluate(evaluator, model, direct: dict, stats: np.ndarray, workers: int,
             nvidia: bool, archive, mode: str = "ring") -> tuple:
    """Run with the same released models, recorder, reset and simulation as Direct."""
    def dataset(name, *, keys_to_cache, cache_dir):
        check(name == TASKS["pusht"] and not keys_to_cache and Path(cache_dir) == fork.clips.HOME,
              "Changed PushT archive")
        return fork.rows.WorldRows(archive, direct["starts"])

    def build(cls, trace):
        return policy_class(cls, trace, mode)

    with ExitStack() as stack, torch.inference_mode():
        stack.enter_context(patch.object(base, "policy_class", build))
        if direct["task"] == "pusht":
            stack.enter_context(patch.object(evaluator.swm.data, "HDF5Dataset", dataset))
        return base.evaluate(evaluator, model, direct, fork.scaler_from(stats), workers, nvidia)


def read_adjustment(packed: dict, n: int, width: int) -> marker.Adjustment:
    """Restore each recorded field using its own dtype, dimensions and digest."""
    fields = dict(command=((n, 25, width), "<f4"), eligible=((n,), "|b1"),
                  gain=((n, 2), "<f8"), wanted=((n, 2), "<f8"), weights=((n, 25), "<f8"),
                  uncapped=((n, 25, 2), "<f8"), predicted=((n, 3, 2), "<f8"))
    check(set(packed) == set(fields), "Incomplete marker diagnostics")
    return marker.Adjustment(**{key:torch.from_numpy(live.payload(packed[key], *spec).copy())
                                for key, spec in fields.items()})


def validate(row: dict, direct: dict, identity: dict, mode: str) -> None:
    """Every original solver input and prediction is identical through the *last* solve."""
    trace, prior = row["trace"], direct["trace"]
    base.reset.validate(row)
    check(all(row[k] == direct[k] for k in ("starts", "task", "n_eval", "train_seed", "eval_seed"))
          and row["n_eval"] == len(row["physical"]) == len(row["episode_successes"]) == 100
          and all(trace[k] == prior[k] for k in ("initial_history_sha256", "action_statistics_sha256",
                                                  "solver_calls", "module_inputs", "first_plan_executed_sha256")),
          "Changed nominal solver call, scale or first plan")
    if row["task"] == "pusht":
        check(all(row["paired_reset"][k] == direct["paired_reset"][k] for k in
                  ("seeds", "rule", "implementation", "reset_sha256", "restored_sha256")),
              "PushT initial state changed")
    scale, commands = np.asarray(row["scale"]), executed(row)
    stops = np.asarray(trace["live_steps"])
    end = np.asarray(prior["live_steps"])
    check(digest(scale) == trace["action_statistics_sha256"]
          and np.array_equal(np.minimum(end, 26), np.minimum(stops, 26))
          and np.all((stops >= 1) & (stops <= 50)) and np.all((stops == 50) | row["episode_successes"])
          and np.array_equal(np.asarray(row["episode_successes"])[end <= 25],
                             np.asarray(direct["episode_successes"])[end <= 25])
          and len(trace["updates"]) == len(trace["solver_calls"]) == 1+int(np.any(stops > 25)),
          "Changed first-hit timing or revived slot")
    for turn, entry in enumerate(trace["updates"]):
        t = 25*turn
        slots = np.flatnonzero(stops > t).tolist()
        call = prior["solver_calls"][turn]
        nominal = live.payload(entry["nominal"], (len(slots), 5, 5*scale.shape[1]), "<f4")
        live.payload(entry["seen"], (len(slots), 7, 192), "<f4")
        check(entry["mode"] == mode and entry["slots"] == call["slots"] == slots and call["step"] == t
              and digest(nominal) == call["plan_sha256"]
              and entry["seen"]["sha256"] == identity["trace"]["identity_latents"][turn]["sha256"]
              and (entry["update"] is None) == (turn == 0), "Changed original path or slots")
        physical = inverse_transform(nominal, scale)
        if turn:
            check(entry["history"] == digest(commands[20:25, slots].transpose(1, 0, 2)),
                  "Different live recent actions")
            adjustment = read_adjustment(entry["update"], len(slots), scale.shape[1])
            actual = adjustment.command.numpy()
            allowed = adjustment.eligible.numpy()
            check(np.array_equal(actual[~allowed], physical[~allowed])
                  and np.array_equal(actual[:, :, 2:], physical[:, :, 2:]), "Invalid motor intervention")
        else:
            actual = physical
            check(entry["history"] == trace["initial_history_sha256"], "Changed pre-start action history")
        for i, slot in enumerate(slots):
            n = min(25, stops[slot]-t)
            check(np.array_equal(commands[t:t+n, slot], actual[i, :n]), "Altered physical queue")


def pilot(task: str, mode: str, attempt: int) -> None:
    """Check the interface on already-used development inputs. No public sampler is invoked."""
    e1.bind_gpu()
    import cv2
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    cv2.setNumThreads(1)
    _, _, config = source.specification("mesa", task, 1, "")
    w, draw = config["weights"][0], config["draws"][0]
    path = source.CACHE/"marker_live"/f"wiring{attempt}"/task/(mode+".json")
    check(not path.exists(), "Keep all previous pilot outputs")
    with h5py.File(source.clips.HOME/"datasets"/(TASKS[task]+".h5"), "r", swmr=True) as archive, \
            sdpa_kernel_context("math"), source.kernel.load_model(evaluator, task, w) as model:
        reference = source.references(config, task, w, draw, archive, True)
        direct, identity, scale = reference[:3]
        check(direct["split"] == "dev", "Only old development inputs are permitted for this pilot")
        result, timing = evaluate(evaluator, model, direct, scale, config["workers"][task], False, archive, mode)
        validate(result, direct, identity, mode)
        source.clips.save(path, dict(row=result, timing=timing), False)
        print("Verified development World queue", task, mode, len(result["trace"]["solver_calls"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--mode", choices=marker.MODES, default="ring")
    parser.add_argument("--pilot", type=int, required=True)
    options = parser.parse_args()
    check(options.pilot > 0, "A positive pilot ID is required")
    pilot(options.task, options.mode, options.pilot)
