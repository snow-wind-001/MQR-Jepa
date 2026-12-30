"""Drive the contact planner through the upstream PushT World and history queue."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_contact_repeat as run
from experiments import mqr_jepa_patch_world as world

old, base = run.calibrated, run.base


def issue(raw: np.ndarray, active: list[int], t: int, queue: dict) -> np.ndarray:
    """Substitute the physical plan before history is updated. Never reactivate a terminated row."""
    check(raw.ndim == 2 and raw.shape[-1] == 2 and raw.dtype == np.float32 and 0 <= t < 50
          and active == sorted(set(active)) and all(0 <= i < len(raw) for i in active),
          "Invalid environment row or clock")
    if not active:
        return raw
    check(queue["at"] == 25*(t//25) and queue["active"][active].all()
          and np.array_equal(raw[active], queue["nominal"][active, t % 25]),
          "Stale nominal action or unexpected upstream queue")
    result = raw.copy()
    result[active] = queue["plan"][active, t % 25]
    check(np.isfinite(result[active]).all(), "Invalid primitive motion")
    return result


def policy_class(upstream, trace: dict, nets, arm: str):
    check(arm in run.WORLD, "Unexpected world branch")
    parent = run.e1.instrumented_history(upstream, None, trace)

    class Contact(parent):
        def __init__(self, policy, history):
            super().__init__(policy, history)
            action, solve = policy.get_action, policy.solver.solve
            model = policy.solver.model
            scaler = policy.process["action"].scaler
            norm = np.stack([scaler.mean_, scaler.scale_])
            limit = float(np.sqrt(np.square(norm[1]).mean()))
            queue = {}
            trace["decisions"] = []

            @torch.inference_mode()
            def observed(observations, *args, **kwargs):
                check(self.t == 25*len(trace["solver_calls"]) and self.t in (0, 25)
                      and self.live, "Unexpected solver invocation")
                slots = list(self.live)
                previous = self.history[slots].copy()
                if self.t == 25:
                    actual = np.stack(trace["_executed"][-5:], axis=1)[slots]
                    check(np.array_equal(actual, previous), "Unexecuted history at replan")
                else:
                    check(slots == list(range(len(history))), "Missing initial slots")
                mode = run.ARMS[arm][self.t//25]
                signatures, fields = {}, {}
                if mode != "direct":
                    latent, imagined = [], []
                    rollout = model.rollout_one_step

                    def capture(*a, **kw):
                        z, u = rollout(*a, **kw)
                        imagined.append(z[:, -1].clone())
                        return z, u

                    def projected(_, __, y):
                        latent.append(y.detach().clone())

                    hook = model.projector.register_forward_hook(projected)
                    try:
                        with patch.object(model, "rollout_one_step", capture), base.scene.capture(model.encoder) as taps:
                            response = solve(observations, *args, **kwargs)
                    finally:
                        hook.remove()
                    check(len(latent) == 2 and len(imagined) == 5 and len(taps[1]["late"]) == 2,
                          "Different image or forecast budget")
                    fields["start"] = latent[0].cpu().numpy()
                    fields["path"] = torch.stack(imagined, 1).cpu().numpy()
                    for i, key in enumerate(("cls_late", "goal_cls_late")):
                        _, tokens, _ = base.rp.strip(taps[1], i, len(slots))
                        q, bits = base.scene.decode(nets.actuator.readers.networks["late"], tokens)
                        fields[key] = q
                        signatures[key] = dict(bits=bits, tokens=digest(tokens.half().cpu().numpy()))
                else:
                    response = solve(observations, *args, **kwargs)
                nominal = inverse_transform(response["actions"].cpu().numpy(), norm)
                revised = nominal
                if mode != "direct":
                    plans, _ = run.plans(nets, fields, previous, nominal, limit, (mode,), run.fit.DEVICE)
                    revised = plans[mode]
                queue["at"] = self.t
                queue["active"] = np.zeros(len(history), dtype=bool)
                queue["active"][slots] = True
                for key, value in (("nominal", nominal), ("plan", revised)):
                    queue[key] = np.full((len(history), 25, 2), np.nan, dtype=np.float32)
                    queue[key][slots] = value
                trace["decisions"].append(dict(method=mode, history=digest(previous), masks=signatures,
                    latent={k: digest(v) for k, v in fields.items()}, nominal=digest(nominal), plan=digest(revised)))
                return response

            def applied(*args, **kwargs):
                return issue(action(*args, **kwargs), self.live, self.t, queue)

            policy.solver.solve = observed
            policy.get_action = applied

    return Contact


def matching_opening(record: dict, baseline: dict) -> None:
    """Align initial physical states and nominal first solve. The executed path is allowed to change."""
    a, b = record["paired_reset"], baseline["paired_reset"]
    left, right = record["trace"], baseline["trace"]
    check(record["starts"] == baseline["starts"]
          and {k: v for k, v in a.items() if k != "physical_prefix"}
          == {k: v for k, v in b.items() if k != "physical_prefix"}
          and all(left[k] == right[k] for k in ("initial_history_sha256", "action_statistics_sha256"))
          and all(left[k][0] == right[k][0] for k in ("solver_calls", "module_inputs")), "Different initial solve")


def matching_prefix(record: dict, baseline: dict) -> None:
    """Require full prefix agreement only for strategies with the same first decision."""
    a, b = record["trace"], baseline["trace"]
    check(run.ARMS[record["arm"]][0] == run.ARMS[baseline["arm"]][0]
          and record["paired_reset"] == baseline["paired_reset"]
          and a["decisions"][0] == b["decisions"][0]
          and all(a[k] == b[k] for k in ("first_plan_executed_sha256", "solver_calls", "module_inputs")),
          "Changed replan input after an identical prefix")


def verify_record(record: dict, direct: dict, native: dict | None) -> None:
    """Check the two independent implementations after action issue and stopping."""
    arm, tr = record["arm"], record["trace"]
    world.reset.validate(record)
    matching_opening(record, direct)
    live = np.flatnonzero(np.asarray(tr["live_steps"]) > 25).tolist()
    check(arm in run.WORLD and len(tr["solver_calls"]) == len(tr["decisions"]) == 1 + bool(live)
          and (not live or tr["solver_calls"][1]["slots"] == live), "Wrong replan count")
    if arm == "frozen":
        check(tr["live_steps"] == direct["trace"]["live_steps"]
              and record["success"] == direct["episode_successes"]
              and tr["all_actions_sha256"] == direct["trace"]["all_actions_sha256"],
              "World Direct failed to reproduce")
    if native is None:
        return
    first, second = run.ARMS[arm]
    prefix = native["prefixes"][first]
    outcome = native["arms"][arm]
    check(record["issued"] == outcome["sent"] and digest(np.asarray(tr["live_steps"], np.int64)) == outcome["stops"]
          and digest(np.asarray(record["success"], bool)) == outcome["success"], "Native or World delivery changed")
    for i, (row, solver, call) in enumerate(zip(tr["decisions"], tr["solver_calls"], prefix["calls"], strict=True)):
        mode = (first, second)[i]
        arrays = native["first"] if i == 0 else prefix["arrays"]
        shapes = {k: [z[0] for z in v] for k, v in call["calls"].items()}
        check(row["method"] == mode and row["history"] == call["issued"] and row["nominal"] == arrays["nominal"]
              and row["plan"] == arrays["plan_"+mode] and solver["inputs"] == call["inputs"]
              and solver["plan_sha256"] == call["plan"] and shapes == tr["module_inputs"][i],
              "Upstream plan, history or module budget differ")
        if mode == "direct":
            check(not row["masks"] and not row["latent"] and row["nominal"] == row["plan"], "Invalid bypass")
        else:
            tags = ("start", "path", "cls_late", "goal_cls_late")
            check(row["masks"] == call["masks"] and row["latent"] == {k: arrays[k] for k in tags},
                  "Different latent path or camera measurement")


@torch.inference_mode()
def main(selection: str, verify: bool, pilot: bool) -> None:
    gpu = run.e1.bind_gpu()
    import cv2
    import eval as evaluator

    cv2.setNumThreads(1)
    check(not (pilot and (selection or verify)), "Pilot cannot use published inputs")
    if pilot:
        spec, book = old.development()
    else:
        run.bind(selection)
        spec, book = old.audited("published")
        receipts = read(run.OUT/"receipts.json")
        check(receipts["selection"] == selection, "Changed native study")
    _, _, inventory = base.observer.study.inputs()
    entries = {}
    for w in spec["weights"]:
        trained = inventory["weights"][str(w)]
        check(trained["weights"] == spec["checkpoints"][str(w)], "Different training weights")
        model = run.fit.checkpoint(w, trained)
        nets = run.previous.networks(w, gpu)
        before = run.previous.hashes(model, nets)
        for draw in spec["draws"]:
            key = old.name(w, draw)
            direct = book[key]["reference"] if pilot else read(old.prior.E1/old.prior.public_name(w, draw))
            if pilot:
                native = read(run.CACHE/"pilot"/(key+".json"))
            else:
                native_path = run.OUT/"published"/(key+".json")
                check(run.sha(native_path) == receipts["cells"]["published"][key], "Changed submission")
                native = read(native_path)
            earlier = {}
            for arm in run.WORLD:
                with patch.object(world, "policy_class", policy_class):
                    record = world.evaluate(evaluator, model, nets, w, draw, arm, spec, book[key])
                verify_record(record, direct, native)
                prefix = run.ARMS[arm][0]
                if prefix in earlier:
                    matching_prefix(record, earlier[prefix])
                earlier[prefix] = record
                if not pilot:
                    path = run.OUT/"upstream"/(key+"-"+arm+".json")
                    run.CLIPS.save(path, record, verify)
                    entries[path.name] = run.sha(path)
                print("Checked contact World", key, arm, flush=True)
                gc.collect()
        check(before == run.previous.hashes(model, nets), "Changed model or sensor")
        del model, nets
        gc.collect()
        torch.cuda.empty_cache()
    if not pilot:
        run.bind(selection)
        run.CLIPS.save(run.OUT/"world.json", dict(selection=selection, cells=entries), verify)
    print("Verified contact World pilot" if pilot else "Verified contact World",
          len(spec["weights"])*len(spec["draws"])*len(run.WORLD), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--selection", default="")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    main(args.selection, args.verify, args.pilot)
