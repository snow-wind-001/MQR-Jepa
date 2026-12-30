"""Apply the already fitted one-episode readout to raw-camera Direct without refitting."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_return_memory as reference
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_raw_camera as native

run, sha, sim = reference.run, reference.sha, reference.sim
NAMES = ("direct",*run.METHODS)
CONTRASTS = ("raw_control","raw_update","local_control","local_update","camera","interaction")


def roots(args) -> tuple[Path,Path]:
    if args.pilot:
        root = run.src.CACHE/f"raw_feedback{args.pilot}"/args.task
        return root,root/"cache"
    root,cache = native.roots(args)
    return root/"policy",cache/"policy"


def options(args) -> argparse.Namespace:
    return argparse.Namespace(task=args.task,pilot=int(bool(args.pilot)),nvidia=False)


def parents(args) -> tuple:
    opts = options(args)
    root,trained,report,book = reference.bind(opts)
    check(args.pilot or read(root/"outcomes.verified.json")==dict(record=sha(root/"outcomes.json")),
          "Earlier camera decisions are not verified")
    return root,trained,report,book,run.parents(opts)


def design(args) -> dict:
    root,_,_,_,data = parents(args)
    files = (Path(__file__),Path(native.__file__),Path(reference.__file__),Path(run.__file__),
             ROOT/"analysis/mqr_jepa_raw_feedback.py",ROOT/"test_mqr_jepa_raw_feedback.py",
             ROOT/"analysis/mqr_jepa_raw_feedback_protocol.md")
    return dict(task=args.task,pilot=args.pilot,methods=list(NAMES),contrasts=list(CONTRASTS),
                code={str(k.relative_to(ROOT)):sha(k) for k in files},physical=data.refs,
                source={k:sha(root/(k+".json")) for k in ("design","fit","choices","outcomes")})


def material(data, key: str) -> tuple:
    """Only read the two original nominal solves and the five matching suffix requests."""
    first = data.first["batches"][key]
    old = run.src.load(data.inputs,key,first)
    record = data.last["batches"][key]
    logged = record["logs"][0]
    model = run.plan.get(data.proposals/(key+".npz"),record["arrays"],
                         ("active","start","target","paths","commands","requests"))
    scale = np.asarray(data.cfg["scale"])
    requests,_ = native.proposals(model,scale)
    # The shared descriptor accepts the candidate group in slots 5..9. Give it
    # raw nominal slots only. Additional counterfactual trajectories are unused.
    raw = {k:np.repeat(model[k][:,:1],10,axis=1) for k in ("active","start","target","paths")}
    raw["requests"] = np.concatenate((requests,requests),axis=1)
    signatures = first["log"]["inputs"]["action"],logged.get("inputs",{}).get("action")
    return old,raw,scale,logged["slots"],signatures


def features(data, pilot: int) -> run.Block:
    chunks = [run.descriptors(*material(data,k)) for k,_,_ in native.batches(pilot)]
    result = run.Block(*(torch.cat(v) for v in zip(*chunks,strict=True)))
    check(len(result.active)==(16 if pilot else 768) and result.active.sum()==len(result.query),
          "Unexpected camera selection")
    return result


def models(fitted: Path, report: dict, d: int) -> dict:
    result = {}
    for k in run.net.KINDS:
        result[k] = []
        for s in run.SEEDS:
            row = report["models"][k][str(s)]
            key = row["selected"]
            w = run.fit.retrieve(fitted/k/str(s)/(key+".npz"),row["candidates"][key]["weights"])
            actor = run.net.ReturnMemory(k,d).double().eval().requires_grad_(False)
            actor.load_state_dict({name:run.cpu(v) for name,v in w.items()})
            result[k].append(actor)
    return result


@torch.inference_mode()
def decisions(x: run.Block, actors: dict, fallback: bool) -> dict:
    probs,actions,scores = [],[],[]
    for name in run.METHODS:
        kind,intervention = (name,"keep") if name in actors else ("ring",name)
        p = torch.stack([net(x.after,x.support,intervention).probability for net in actors[kind]])
        a,score = run.net.select(p)
        choice = torch.zeros(len(x.active),dtype=torch.long)
        if not fallback:
            choice[x.active] = a
        probs.append(p)
        actions.append(choice)
        scores.append(score)
    return dict(probabilities=run.array(torch.stack(probs)),scores=run.array(torch.stack(scores)),
                actions=run.array(torch.stack([torch.zeros_like(actions[0]),*actions],1)))


def submit(args) -> None:
    root,cache = roots(args)
    spec = design(args)
    sim.save(root/"design.json",spec,args.verify)
    _,trained,report,_,data = parents(args)
    x = features(data,args.pilot)
    nets = models(trained,report,len(data.cfg["scale"][0]))
    result = decisions(x,nets,report["fallback"])
    signs = run.fit.retain(cache/"decisions.npz",result,args.verify)
    check(spec==design(args),"Frozen camera transfer changed")
    sim.write(root/"choices.json",dict(design=sha(root/"design.json"),data=run.fingerprints(x),
                                     arrays=signs),args.verify)
    print("Verified frozen raw decisions",args.task,len(x.active),flush=True)


if __name__=="__main__":
    submit(run.direction.options(__doc__))
