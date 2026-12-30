"""Cross-check staged action gradients in the upstream World, queue and history wrapper."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_patch_world as world
from experiments import mqr_jepa_staged_repeat as run

base_class = world.policy_class


@torch.inference_mode(False)
@torch.no_grad()
def opening(model, controller, info: dict) -> tuple:
    """The solver sees only the first RGB, goal RGB and five pre-start commands."""
    inputs = {k:info[k].to(run.fit.DEVICE).clone() for k in ("pixels","goal","action")}
    start = model.encode(dict(inputs))["emb"][:,-1]
    target = model._encode_goal(inputs)
    solution = controller.first(model,start,target,inputs["action"][:,0])
    path = torch.cat((start[:,None],target[:,None],solution.prediction),1)
    terms = {k:digest(v) for k,v in run.stage.previous.values(solution).items()}
    record = dict(latent=run.e1.array_digest(path),terms=terms,backward=int(solution.gradient is not None))
    return solution.actions,record


def policy_class(upstream, trace: dict, controllers: tuple, arm: str):
    """Replace only the first model decision. The queue still applies actual commands before history."""
    check(arm in run.WORLD,"Unknown public branch")
    prefix,enabled = run.ARMS[arm]
    _,policies,readers = controllers
    parent = base_class(upstream,trace,readers,run.old.PRIMARY if enabled else "frozen")

    class Live(parent):
        def __init__(self, policy, history):
            super().__init__(policy,history)
            trace["opening"] = {}
            if prefix == "frozen":
                return
            owner = self
            model = policy.solver.model

            class FirstModel:
                def __getattr__(self, key):
                    return getattr(model,key)

                def get_action(self, info, horizon=1, prefix_actions=None):
                    check(horizon == 5 and prefix_actions is None and owner.t in (0,25),
                          "Nonstandard planning call")
                    if owner.t == 25:
                        check(trace["opening"],"Replan before the first observation")
                        return model.get_action(info,horizon=horizon)
                    check(not trace["opening"] and owner.live == list(range(len(history))),"Repeated first plan")
                    action,trace["opening"] = opening(model,policies[prefix],info)
                    return action

            policy.solver.model = FirstModel()
    return Live


def verify(record: dict, native: dict, direct: dict) -> None:
    world.reset.validate(record)
    arm,tr = record["arm"],record["trace"]
    check(arm in run.WORLD and record["starts"] == native["origins"] == direct["starts"]
          and record["weight"] == native["weight"] and record["eval_seed"] == native["draw"],
          "Different source or weight")
    left,right = record["paired_reset"],direct["paired_reset"]
    check({k:v for k,v in left.items() if k != "physical_prefix"}
          == {k:v for k,v in right.items() if k != "physical_prefix"} and
          all(tr[k] == direct["trace"][k] for k in ("initial_history_sha256","action_statistics_sha256")),
          "Different reset, normalization or initial commands")
    name,late = run.ARMS[arm]
    receipt = native["prefixes"][name]
    output = native["arms"][arm]
    live = np.flatnonzero(np.asarray(tr["live_steps"])>25).tolist()
    check(record["issued"] == output["sent"] and digest(np.asarray(record["success"],bool)) == output["success"]
          and digest(np.asarray(tr["live_steps"],np.int64)) == output["stops"]
          and len(tr["solver_calls"]) == len(receipt["calls"]) == 1+bool(live),
          "Different actions, live count or termination")
    for j,(u,v) in enumerate(zip(tr["solver_calls"],receipt["calls"],strict=True)):
        check(u["slots"] == (live if j else list(range(len(record["starts"]))))
              and u["inputs"] == v["inputs"] and u["plan_sha256"] == v["plan"]
              and tr["module_inputs"][j] == {k:[q[0] for q in a] for k,a in v["calls"].items()},
              "Wrong observation, model budget or proposal")
    call = receipt["calls"][0]
    if name == "frozen":
        check(not tr["opening"],"Modified Direct")
        world.verify({**record,"arm":run.old.PRIMARY if late else "frozen"},direct,None,
                     run.old.PRIMARY if late else "frozen")
    else:
        check(tr["opening"] == {k:call[k] for k in ("latent","terms","backward")} and call["backward"] == 1,
              "Changed gradient or proposal")
    if live:
        second = tr["revision"]
        check(second["history"] == receipt["calls"][1]["issued"] and second["slots"] == live
              and second["masks"] == (receipt["calls"][1]["masks"] if late else {})
              and second["plan"] == output["plan"], "Replan was not executed as recorded")
    else:
        check(not tr["revision"],"Additional image after termination")


@torch.no_grad()
def main(selection: str, pilot: bool, verify_only: bool) -> None:
    check(not (pilot and verify_only),"Pilot and audit are separate")
    ledger = {} if pilot else read(run.OUT/"receipts.json")
    entries = {}
    for b in run.batches(selection,pilot,world=True):
        import eval as evaluator

        if not pilot:
            check(ledger["selection"] == selection and run.sha(b.record) == ledger["cells"][b.group][b.key],
                  "Changed native record")
        native = read(b.record)
        direct = b.original["reference"] if pilot else read(run.old.prior.E1/run.old.prior.public_name(b.weight,b.draw))
        for arm in run.WORLD:
            with patch.object(world,"policy_class",policy_class):
                record = world.evaluate(evaluator,b.model,b.controllers,b.weight,b.draw,arm,b.spec,b.original)
            verify(record,native,direct)
            if not pilot:
                file = run.OUT/"upstream"/(b.key+"-"+arm+".json")
                run.clips.save(file,record,verify_only)
                entries[file.name] = run.sha(file)
            print("Checked staged World",b.key,arm,flush=True)
            gc.collect()
        del b
    if not pilot:
        check(len(entries)==36,"Incomplete public cases")
        run.clips.save(run.OUT/"world.json",dict(selection=selection,cells=entries),verify_only)
    print("Verified staged World",4 if pilot else len(entries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection",default="")
    flag = parser.add_mutually_exclusive_group()
    flag.add_argument("--pilot",action="store_true")
    flag.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    main(args.selection,args.pilot,args.verify)
