"""Attach the common two-VJP rule to the released Direct solver and SWM World."""
from __future__ import annotations

import base64
from contextlib import ExitStack
from pathlib import Path
import sys
import time
from unittest.mock import patch
import zlib

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_arrival_live import unpack_array
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, executed
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_temporal_replan as fork

base, e1 = fork.kernel.live, fork.e1
VARIANT = fork.ARMS[fork.PRIMARY]


def payload(entry: dict, shape: tuple[int, ...], dtype: str) -> np.ndarray:
    """Decode a typed trace and bind its bytes to the exact array signature."""
    check(entry["shape"] == list(shape) and entry["dtype"] == dtype, "Incorrect payload type or axes")
    raw = zlib.decompress(base64.b64decode(entry["zlib_base64"], validate=True))
    array = np.frombuffer(raw, dtype=dtype).reshape(shape)
    check(digest(array) == entry["sha256"] and np.isfinite(array).all(), "Incorrect payload contents")
    return array


def validate_inputs(log: dict, shape: dict, count: int, width: int) -> dict:
    """Verify all five contexts and recover each correction including scalar diagnostics."""
    expected = dict(encoder=[[count,3,224,224]]*2, intent_actor=[[count,192]]*5,
                    predictor=[[count,i,192] for i in (1,2,3,3,3)],
                    action_encoder=[[count,i,width] for i in (1,1,1,1,2,1,3,1,3,1,3)])
    check(shape == expected, "Different prediction context or action history")
    payload(log["seen"], (count,7,192), "<f4")
    commands = (count,5,width)
    payload(log["nominal"], commands, "<f4")
    spec = {name:(commands, "<f4") for name in ("actions","step","gradient")}
    spec.update({name:((count,), "<f8") for name in ("beta","factor","work")})
    spec.update(loss=((count,), "<f4"), capped=((count,), "|b1"))
    data = log["correction"]
    check(set(data) == set(spec), "Missing or extra correction field")
    return {k:payload(data[k], *types) for k,types in spec.items()}


def policy_class(upstream, trace: dict):
    """One fresh memory per rollout. The sensor consumes the original unmodified image."""
    parent = e1.instrumented_history(upstream, None, trace)

    class Temporal(parent):
        def __init__(self, policy, initial_history):
            super().__init__(policy, initial_history)
            self.memory = None
            trace["updates"], trace["boundary"] = [], []
            model = policy.solver.model
            original = model.get_action
            check(not model.training and not any(p.requires_grad for p in model.parameters()),
                  "The released backbone must stay frozen")

            def adjust(*args, **kwargs):
                second = self.t == 25
                check(self.t in (0,25) and len(trace["updates"]) == int(second) and self.live
                      and second == (self.memory is not None)
                      and (second or self.live == list(range(len(initial_history)))),
                      "Unscheduled or leaking solver")
                if second:
                    history = np.stack(trace["_executed"][20:25], 1)[self.live]
                    check(np.array_equal(history, self.history[self.live]), "Unissued command in memory")
                torch.cuda.synchronize()
                begin = time.perf_counter()
                capture = base.Capture(model, True)
                capture.plan = original
                path, goal, nominal = capture(*args, **kwargs)
                torch.cuda.synchronize()
                after = time.perf_counter()
                with torch.inference_mode(False), torch.enable_grad():
                    action = fork.policy.decide(path, goal, capture.leaves, VARIANT, previous=self.memory,
                                                slots=self.live if second else None)
                    self.memory = None if second else fork.policy.store(path, VARIANT)
                torch.cuda.synchronize()
                finish = time.perf_counter()
                seen = torch.cat((path.start[:,None], goal[:,None], path.prediction.detach()), 1)
                log = dict(slots=list(self.live), seen=base.pack(seen), nominal=base.pack(nominal),
                           bytes=0 if second else self.memory.nbytes, feedback=len(self.live) if second else 0,
                           vjp=1, correction={k:base.pack(v) for k,v in action._asdict().items()})
                trace["updates"].append(log)
                trace.setdefault("_timing", []).append(dict(plan_ms=(after-begin)*1000.,
                                                            feedback_ms=(finish-after)*1000.))
                return action.actions
            self.adjust = adjust

        def get_action(self, info_dict, **kwargs):
            if self.t in (0,25):
                slots = np.flatnonzero(~np.asarray(info_dict.get("terminated", np.zeros(len(self.history))),
                                                    dtype=bool).reshape(-1)).tolist()
                trace["boundary"].append(dict(slots=slots,
                    images={k:digest(np.asarray(info_dict[k])[slots, -1]) for k in ("pixels","goal")}))
            with patch.object(self.policy.solver.model, "get_action", self.adjust):
                return super().get_action(info_dict, **kwargs)
    return Temporal


def evaluate(evaluator, model, reference: dict, stats: np.ndarray, workers: int,
             nvidia: bool, archive) -> tuple:
    """Use only the assigned PushT rows in the original World and history builder."""
    def dataset(name, *, keys_to_cache, cache_dir):
        check(name==TASKS["pusht"] and not keys_to_cache and Path(cache_dir)==fork.clips.HOME,
              "Changed SWM source")
        return fork.rows.WorldRows(archive, reference["starts"])

    with ExitStack() as context, torch.inference_mode():
        context.enter_context(patch.object(base, "policy_class", policy_class))
        if reference["task"] == "pusht":
            context.enter_context(patch.object(evaluator.swm.data, "HDF5Dataset", dataset))
        return base.evaluate(evaluator, model, reference, fork.scaler_from(stats), workers, nvidia)


def validate(row: dict, direct: dict, identity: dict) -> None:
    """Control input agreement is required only before the intervention."""
    t, old = row["trace"], direct["trace"]
    check(all(row[k]==direct[k] for k in ("starts","task","n_eval","train_seed","eval_seed"))
          and row["n_eval"] == len(row["episode_successes"]) == len(row["physical"]) == 100
          and all(t[k] == old[k] for k in ("initial_history_sha256","action_statistics_sha256"))
          and t["solver_calls"][0]["inputs"] == old["solver_calls"][0]["inputs"]
          and t["module_inputs"][0] == old["module_inputs"][0], "Changed World reference")
    base.reset.validate(row)
    if row["task"]=="pusht":
        a,b = row["paired_reset"], direct["paired_reset"]
        check(all(a[k]==b[k] for k in ("seeds","rule","implementation","reset_sha256","restored_sha256")),
              "Different reset before intervention")
    scales = np.asarray(row["scale"])
    issued = executed(row)
    stops = np.asarray(t["live_steps"])
    check(digest(scales)==t["action_statistics_sha256"] and np.all((stops>=1)&(stops<=50))
          and len(stops)==100 and np.all(np.asarray(row["episode_successes"],bool) | (stops==50))
          and len(t["updates"]) == len(t["solver_calls"]) == len(t["module_inputs"])
          == len(t["boundary"]) == (1+int(np.any(stops>25))), "Wrong timeline or units")
    for i, (log, call, shape, rgb) in enumerate(zip(t["updates"],t["solver_calls"],t["module_inputs"],
                                                  t["boundary"],strict=True)):
        slots = np.flatnonzero(stops > i*25).tolist()
        correction = validate_inputs(log, shape, len(slots), 5*scales.shape[1])
        restored = correction["actions"]
        nominal = unpack_array(log["nominal"])
        step = correction["step"]
        check(np.array_equal(nominal+step,restored) and np.isfinite(restored).all()
              and digest(restored) == call["plan_sha256"]
              and list(map(digest, restored)) == call["per_slot_sha256"]
              and np.linalg.norm(step.reshape(len(step),25,-1),axis=2).max() <= .200001,
              "Queue changed the standardized plan")
        if i == 0:
            check(digest(nominal) == old["solver_calls"][0]["plan_sha256"]
                  and log["seen"]["sha256"] == identity["trace"]["identity_latents"][0]["sha256"]
                  and log["correction"]["beta"]["sha256"] == digest(np.zeros(len(slots),np.float64)),
                  "Different initial proposal")
        state = (192*4 + (192+scales.shape[1])*8) * 100 if i==0 else 0
        check(log["slots"] == call["slots"] == rgb["slots"] == slots and log["vjp"]==1
              and call["step"] == i*25 and log["feedback"] == i*len(slots) and log["bytes"]==state,
              "Incorrect solve cost or live slots")
        commands = inverse_transform(restored, scales)
        for j, slot in enumerate(slots):
            n = min(25, stops[slot]-25*i)
            check(np.array_equal(issued[25*i:25*i+n,slot],commands[j,:n]), "Undelivered actions")


def compare_world(row: dict, before: dict, later: dict, log: dict, images: dict) -> None:
    """Require live and native nominal paths, updates, deliveries and positions to agree."""
    trace = row["trace"]
    facts = later[fork.PRIMARY]
    check(facts["hits"].tolist()==row["episode_successes"] and facts["stops"].tolist()==trace["live_steps"]
          and [digest(images[k]) for k in ("pixels","goal")] ==
              [trace["boundary"][0]["images"][k] for k in ("pixels","goal")],
          "Changed initial frames or outcomes")
    for i, entry in enumerate(trace["updates"]):
        recorded = before if i==0 else facts
        for k, proof in entry["correction"].items():
            check(digest(recorded[k]) == proof["sha256"], "Different live "+k)
        if i:
            live = later["live"]
            check(log["slots"]==entry["slots"] and log["inputs"]==trace["solver_calls"][1]["inputs"]
                  and all(digest(live[k])==entry[k]["sha256"] for k in ("seen","nominal"))
                  and trace["boundary"][1]["images"] == dict(pixels=digest(live["rgb"]),
                                                               goal=digest(live["target"])),
                  "Mismatched World observations or replan")
    commands = executed(row)
    for i, t in enumerate(facts["stops"]):
        position = np.asarray(row["physical"][i]["after"])
        check(np.array_equal(facts["sent"][i,:t], commands[:t,i])
              and fork.same_path(facts["positions"][i,:t], position, row["task"]), "Unmatched World path")
