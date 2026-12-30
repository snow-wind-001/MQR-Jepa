"""Live first derivative and contact response from the same two observation encodes."""
from __future__ import annotations

from unittest.mock import patch

import numpy as np
import torch

from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_joint_repeat as run
from experiments import mqr_jepa_staged_world as existing

world, dev, base = existing.world, run.dev, run.base
cp = run.armatures.cp
PLAIN = {"frozen": "frozen", "backward": "adjoint_frozen_late"}


def estimator(arm: str) -> str:
    check(arm in run.WORLD and arm not in PLAIN, "Not a public joint control")
    return "ring" if arm == "free" else dev.METHODS[arm]


@torch.inference_mode(False)
@torch.no_grad()
def opening(model, controller, nets, inputs: dict, history: np.ndarray,
            stats: np.ndarray, arm: str) -> tuple:
    """Derive a corrected [B,5,10] command in situ, without archived proposals."""
    mode, intervention = run.armatures.MODES[estimator(arm)]
    info = {k:inputs[k].to(run.fit.DEVICE).clone() for k in ("pixels", "goal", "action")}
    with base.scene.capture(model.encoder) as (_, outputs):
        start = model.encode(dict(info))["emb"][:, -1]
        target = model._encode_goal(info)
    check(len(outputs["late"]) == 2, "Extra image")
    moments, bits = [], {}
    for j, name in enumerate(("cls_late", "goal_cls_late")):
        _, tokens, _ = base.rp.strip(outputs, j, len(history))
        x, sig = base.scene.decode(nets.actuator.readers.networks["late"], tokens)
        bits[name] = dict(bits=sig, tokens=digest(tokens.half().cpu().numpy()))
        moments.append(torch.as_tensor(x, device=start.device))
    adj = controller.first(model, start, target, info["action"][:, 0])
    unit = float(np.sqrt(np.square(stats[1]).mean()))
    u = dev.inverse_transform(adj.proposed.cpu().numpy(), stats)
    physical = torch.as_tensor(u, device=start.device)
    last = torch.as_tensor(history[:, -1], device=start.device)
    dz = cp.od.increments(start, adj.prediction)
    local = cp.linearize(nets.readers[mode], *moments, last, physical, start, dz,
                         nets.actuator.pair, unit, intervention)
    scales = torch.as_tensor(stats[1], device=start.device)
    joint = dev.control.solve(adj.proposed, adj.gradient, adj.step, scales, local, protect=arm != "free")
    record = dict(history=digest(history), masks=bits, start=digest(start.cpu().numpy()),
                  path=digest(adj.prediction.cpu().numpy()), nominal=digest(u),
                  terms={k:digest(v) for k,v in run.stage.previous.values(adj).items()},
                  linear={k:digest(v.cpu().numpy()) for k,v in local._asdict().items()},
                  solved={k:digest(v.cpu().numpy()) for k,v in joint._asdict().items()})
    return joint.actions, record


def policy_class(upstream, trace: dict, components: tuple, arm: str):
    """World keeps its history, preprocessing, solver queue and termination handling."""
    controllers, nets = components
    if arm in PLAIN:
        return existing.policy_class(upstream, trace, controllers, PLAIN[arm])
    estimator(arm)
    parent = existing.base_class(upstream, trace, nets.actuator, run.old.PRIMARY)

    class Live(parent):
        def __init__(self, policy, history):
            super().__init__(policy, history)
            model, owner = policy.solver.model, self
            scale = policy.process["action"].scaler
            stats = np.stack([scale.mean_, scale.scale_])
            trace["joint"] = {}

            class First:
                def __getattr__(self, key):
                    return getattr(model, key)

                def get_action(self, info, horizon=1, prefix_actions=None):
                    check(owner.t in (0, 25) and horizon == 5 and prefix_actions is None, "Wrong clock")
                    if owner.t == 25:
                        check(trace["joint"], "Replanning before first commitment")
                        return model.get_action(info, horizon=horizon)
                    check(not trace["joint"] and owner.live == list(range(len(history)))
                          and np.array_equal(owner.history, history), "Changed past")
                    result, trace["joint"] = opening(model, controllers[1]["adjoint_frozen"], nets, info,
                                                     owner.history.copy(), stats, arm)
                    return result

            policy.solver.model = First()

    return Live


def upstream(b: run.Batch, archive, arm: str) -> dict:
    import eval as evaluator

    def dataset(name, *, keys_to_cache, cache_dir):
        check(name == "pusht_expert_train" and not keys_to_cache and run.Path(cache_dir) == run.clips.HOME,
              "Unexpected archive read")
        return dev.restricted.WorldRows(archive, b.fact["starts"])

    with patch.object(evaluator.swm.data, "HDF5Dataset", dataset), patch.object(world, "policy_class", policy_class):
        return world.evaluate(evaluator, b.model, (b.controllers, b.nets), b.weight, b.draw, arm, b.spec, b.original)


def validate(b: run.Batch, record: dict, arm: str, native: dict) -> None:
    world.reset.validate(record)
    direct = b.original["reference"] if b.group == "pilot" else read(
        run.old.prior.E1/run.old.prior.public_name(b.weight, b.draw))
    output = native["arms"][arm]
    tr = record["trace"]
    call, adj, _, fields = run.initial(b)
    entry = native["prefixes"][dev.ARMS[arm][0]]
    live = np.flatnonzero(np.asarray(tr["live_steps"]) > 25).tolist()
    def common(r):
        return {k:v for k,v in r["paired_reset"].items() if k != "physical_prefix"}
    check(record["arm"] == arm and record["weight"] == b.weight and record["eval_seed"] == b.draw
          and record["starts"] == native["origins"] == direct["starts"] and common(record) == common(direct)
          and record["model"] == b.spec["checkpoints"][str(b.weight)] and all(
              tr[k] == direct["trace"][k] for k in ("initial_history_sha256", "action_statistics_sha256"))
          and record["issued"] == output["sent"] and digest(np.asarray(record["success"], bool)) == output["success"]
          and digest(np.asarray(tr["live_steps"], np.int64)) == output["stops"]
          and len(tr["solver_calls"]) == len(entry["calls"]) == 1 + bool(live), "Changed inputs or issued plan")
    if arm in PLAIN:
        initial = call["plan"] if arm == "frozen" else digest(adj["first"])
        if arm == "frozen":
            check(not tr["opening"], "Changed Direct")
            world.verify(record, direct, None, arm)
        else:
            check(tr["opening"]["backward"] == 1 and tr["opening"]["terms"] ==
                  {k[6:]:digest(v) for k,v in adj.items() if k.startswith("first_")}, "Wrong backward solve")
    else:
        selected = estimator(arm)
        decision = native["decision"]
        initial = decision[arm+"_actions"]
        check(tr["joint"] == dict(history=call["issued"], masks=call["masks"], start=digest(fields["start"]),
              path=digest(fields["path"]), nominal=digest(fields["plan_off"]),
              terms={k[6:]:digest(v) for k,v in adj.items() if k.startswith("first_")},
              linear={k:digest(fields[selected+"_"+k]) for k in cp.Linearization._fields},
              solved={k:decision[arm+"_"+k] for k in dev.control.Joint._fields}), "Changed joint solve")
    for j, (u,v) in enumerate(zip(tr["solver_calls"], entry["calls"], strict=True)):
        check(u["slots"] == (live if j else list(range(len(record["starts"])))) and u["inputs"] == v["inputs"]
              and u["plan_sha256"] == (v["plan"] if j else initial)
              and tr["module_inputs"][j] == {k:[q[0] for q in a] for k,a in v["calls"].items()},
              "Different call count or planned actions")
    if live:
        second, actual = tr["revision"], entry["calls"][1]
        check(second["history"] == actual["issued"] and second["slots"] == live
              and second["masks"] == ({} if arm == "frozen" else actual["masks"])
              and second["plan"] == output["plan"], "Incorrect live plan")
    else:
        check(not tr["revision"], "Unexpected replan")
