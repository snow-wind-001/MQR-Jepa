"""Run the locked feedback and frozen controls inside the published upstream PushT queue."""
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
from experiments import mqr_jepa_feedback_repeat as repeat
from experiments import mqr_jepa_joint_world as upstream

dev, joint, fb = repeat.dev, repeat.parent, repeat.fb
sha, world, tensor = dev.sha, upstream.world, torch.from_numpy
ARMS = ("feedback","frozen")


def physical_slots(slots: list, nominal: np.ndarray, corrected: np.ndarray, batch: int) -> dict:
    """Build a queue on the original row indices. Dropped rows have no eligible command."""
    check(0 < len(slots) <= batch and sorted(set(slots)) == slots and 0 <= min(slots) and max(slots)<batch
          and nominal.shape == corrected.shape == (len(slots),25,2)
          and nominal.dtype==corrected.dtype==np.float32 and np.isfinite(nominal).all()
          and np.isfinite(corrected).all() and np.array_equal(nominal[:,20:], corrected[:,20:]),
          "Unprotected tail or invalid feedback slots")
    plans = dict(eligible=np.zeros(batch,bool))
    plans["eligible"][slots] = True
    for tag,x in (("nominal",nominal),("revised",corrected)):
        plans[tag] = np.full((batch,25,2),np.nan,dtype=np.float32)
        plans[tag][slots] = x
    return plans


def hashes(data: dict) -> dict:
    return {k:digest(x.numpy() if torch.is_tensor(x) else x) for k,x in data.items()}


@torch.inference_mode(False)
@torch.no_grad()
def anticipate(model, local, motion, spec, start, image, issued, previous, scale) -> tuple:
    path, dz = dev.imagine(model,start,issued,scale)
    anchor = fb.anticipate(local,tensor(image),tensor(previous[:,-1]).double(),tensor(issued).double(),
                           dz,motion,spec)
    return anchor, hashes(dict(path=path,issued=issued,**anchor._asdict()))


@torch.inference_mode(False)
@torch.no_grad()
def replan(model,local,motion,spec,start,image,goal,previous,stats,nominal,slots,initial,anchor) -> tuple:
    unit = float(np.sqrt(np.mean(stats[1]**2)))
    last = tensor(previous[:,-1]).double()
    pair = dict(cls_late=image,goal_cls_late=goal)
    offset, visible = dev.base.translate(pair,"late")
    baseline = motion.revise(last,tensor(nominal).double(),tensor(offset),tensor(visible),unit)[0].float()
    path,dz = dev.imagine(model,start,baseline.numpy(),stats)
    subset = fb.Anchor(*(x[slots] for x in anchor))
    mem = fb.identify(subset,tensor(initial[slots]),tensor(image),tensor(goal),spec.evidence)
    result = fb.revise(local,mem,tensor(image),tensor(goal),last,tensor(nominal),baseline,dz,motion,unit,spec)
    record = hashes(dict(path=path,nominal=nominal,late=baseline,**mem._asdict(),**result._asdict()))
    return baseline.numpy(),result.issue.numpy(),record


def policy_class(cls, trace: dict, controllers: tuple, name: str):
    """Start with exactly the sealed joint proposal and L, then revise only a live L command."""
    check(name in ARMS, "Unexpected deployment")
    trained, nets, cpu, contact = controllers
    parent = upstream.policy_class(cls,trace,(trained,nets),"joint")
    spec = fb.METHODS[name]

    class Live(parent):
        def __init__(self, policy, history):
            net = policy.solver.model
            super().__init__(policy,history)
            scale = policy.process["action"].scaler
            stats = np.stack([scale.mean_,scale.scale_])
            original, take = policy.solver.solve, policy.get_action
            plans, memory = {},{}
            trace["feedback"] = []
            local = contact[spec.model]
            motion = dev.fitted.old.response()

            @torch.inference_mode()
            def observed(observations,*args,**kwargs):
                check(self.t in (0,25) and self.t==25*len(trace["feedback"]), "Unexpected callback")
                slots = list(self.live)
                previous = self.history[slots].copy()
                projection = []
                hook = net.projector.register_forward_hook(lambda m,x,y:projection.append(y.detach().cpu().numpy()))
                try:
                    with dev.base.scene.capture(net.encoder) as (_,outputs):
                        response = original(observations,*args,**kwargs)
                finally:
                    hook.remove()
                check(len(projection)==len(outputs["late"])==2 and projection[0].shape==(len(slots),192),
                      "World solver did not provide two live views")
                images = []
                for j in range(2):
                    _, tokens, _ = dev.base.rp.strip(outputs,j,len(slots))
                    moment,_ = dev.base.scene.decode(nets.actuator.readers.networks["late"],tokens)
                    images.append(moment)
                start = projection[0]
                action = dev.joint.inverse_transform(response["actions"].cpu().numpy(),stats)
                if self.t == 0:
                    check(not memory and slots==list(range(len(history))), "Missing first plan")
                    anchor, log = anticipate(cpu,local,motion,spec,start,images[0],action,previous,stats)
                    memory.update(anchor=anchor,initial=images[0],issued=action)
                else:
                    check(memory and not plans and np.array_equal(previous,memory["issued"][slots,-5:]),
                          "Actual first leg differed from the anticipated request")
                    late,adjusted,log = replan(cpu,local,motion,spec,start,*images,previous,stats,action,slots,
                                                memory["initial"],memory["anchor"])
                    check(digest(late)==trace["revision"]["plan"],"L mismatch")
                    plans.update(physical_slots(slots,late,adjusted,len(history)))
                trace["feedback"].append(dict(slots=slots,history=digest(previous),start=digest(start),
                                               cls_late=digest(images[0]),goal_cls_late=digest(images[1]),data=log))
                return response

            def deliver(*args,**kwargs):
                return world.issue(take(*args,**kwargs),self.live,self.t,plans)

            policy.solver.solve = observed
            policy.get_action = deliver
    return Live


def evaluate(b,archive,arm: str,cpu,nets) -> dict:
    import eval as evaluator

    def dataset(name,*,keys_to_cache,cache_dir):
        check(name=="pusht_expert_train" and not keys_to_cache and Path(cache_dir)==joint.clips.HOME,
              "Unknown dataset")
        return dev.joint.restricted.WorldRows(archive,b.fact["starts"])

    with patch.object(evaluator.swm.data,"HDF5Dataset",dataset), patch.object(world,"policy_class",policy_class):
        return world.evaluate(evaluator,b.model,(b.controllers,b.nets,cpu,nets),b.weight,b.draw,arm,b.spec,b.original)


def validate(b, arm: str, record: dict, row: dict) -> None:
    world.reset.validate(record)
    old = read(b.record)
    prior = read(b.external("joint"))
    if b.group!="pilot":
        check(sha(b.external("joint"))==read(joint.OUT/"world.json")["files"][b.name+"/joint"],
              "Unverified prior World")
    upstream.validate(b,prior,"joint",old)
    track, earlier = record["trace"],prior["trace"]
    output = row["arms"][arm]
    check(record["arm"]==arm and record["issued"]==output["sent"]
          and digest(np.asarray(record["success"],bool))==output["success"]
          and digest(np.asarray(track["live_steps"],np.int64))==output["stops"]
          and all(record[k]==prior[k] for k in ("task","model","weight","eval_seed","starts","paired_reset"))
          and all(track[k]==earlier[k] for k in ("initial_history_sha256","action_statistics_sha256",
                                                  "joint","solver_calls","module_inputs","revision"))
          and len(track["feedback"])==2, "Different live trajectory or camera")
    current = old["prefixes"]["joint"]
    for i,phase in enumerate(("first","second")):
        event = track["feedback"][i]
        call = current["calls"][i]
        check(event["history"]==call["issued"] and event["slots"]==track["solver_calls"][i]["slots"],
              "Reactivated slot or unissued prior")
        if not i:
            _,_,_,signals = joint.initial(b)
            expected = {k:digest(signals[k]) for k in ("start","cls_late","goal_cls_late")}
        else:
            expected = current["after"]
        check(all(event[k]==expected[k] for k in ("start","cls_late","goal_cls_late")),
              "Wrong sensor input")
        for key,value in event["data"].items():
            label = key if key in ("path","issued","late","nominal") else arm+"_"+key
            check(value==row[phase][label], "Wrong live calculation "+label)
    check(track["feedback"][1]["data"]["issue"]==output["plan"],"Unissued revised command")


def collect(args) -> None:
    import h5py
    import hdf5plugin  # noqa: F401

    reference = 2 if args.pilot else 0
    folder,_ = repeat.roots(reference)
    path = folder/"receipts.json"
    check(sha(folder/"design.json")==read(path)["design"] and
          (args.pilot or read(path.with_suffix(".verified.json"))==dict(record=sha(path))),
          "Require submitted response trajectories")
    verified = read(path)["cells"]
    files = [Path(__file__),Path(upstream.__file__),Path(world.__file__),Path(repeat.__file__),
             ROOT/"test_mqr_jepa_feedback_world.py",ROOT/"analysis/mqr_jepa_feedback_repeat_protocol.md"]
    config = dict(arms=list(ARMS),source=sha(path),code={str(p.relative_to(ROOT)):sha(p) for p in files})
    target = folder/(f"world{args.pilot}" if args.pilot else "world")
    dev.save(target/"design.json",config,args.verify)
    audit = {}
    active = None
    with h5py.File(dev.joint.clips.SOURCE,"r",swmr=True) as archive:
        for b in joint.batches("" if args.pilot else repeat.ORIGINAL["design"],bool(args.pilot),True):
            key = "dev-pusht-"+b.key if args.pilot else b.name
            source = folder/"cells"/(key+".json")
            check(sha(source)==verified[key],"Changed paired branch")
            if active!=b.weight:
                active = b.weight
                cpu,nets = dev.networks(active,True)
                before = repeat.fit.hashes(cpu)
            for arm in ARMS:
                record = evaluate(b,archive,arm,cpu,nets)
                validate(b,arm,record,read(source))
                dest = target/(b.key+"-"+arm+".json")
                dev.save(dest,record,args.verify)
                audit[b.key+"/"+arm] = sha(dest)
                print("Rebuilt live contact response",key,arm,flush=True)
                gc.collect()
            check(repeat.fit.hashes(cpu)==before,"Changed auxiliary world")
    check(len(audit)==(2 if args.pilot else 18) and sha(path)==config["source"]
          and all(sha(ROOT/k)==v for k,v in config["code"].items()),"Changed World run")
    dev.seal(target/"world.json",dict(design=sha(target/"design.json"),cells=audit),args.verify)
    print("Verified live contact response",len(audit),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--pilot",type=int,default=0)
    modes.add_argument("--verify",action="store_true")
    collect(parser.parse_args())
