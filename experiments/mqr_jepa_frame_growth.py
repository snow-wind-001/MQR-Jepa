"""Replay the ordinary E1 suffix candidates prequentially with a bounded set of state columns."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_return_memory as previous
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from mqr.jepa import frame_growth as memory

run, sha, sim = previous.run, previous.sha, previous.sim
value, fit = memory.value, run.fit
SHADOW = ("mask","previous","no_image","no_value")


def roots(args) -> tuple[Path, Path]:
    if args.pilot:
        root = run.src.CACHE/f"growth{args.pilot}"/args.task
        return root, root/"cache"
    root,cache = run.roots(args)
    return root/"growth",cache/"growth"


def parents(args) -> tuple:
    opts = argparse.Namespace(task=args.task,pilot=int(bool(args.pilot)),nvidia=False)
    root,cache,report,book = previous.bind(opts)
    source = read(root/"outcomes.json")
    check(source["choices"]==sha(root/"choices.json") and
          (args.pilot or read(root/"outcomes.verified.json")==dict(record=sha(root/"outcomes.json"))),
          "Require a verified single-episode control")
    return root,cache,report,book,run.parents(opts)


def design(args, gpu: str) -> dict:
    root,_,_,_,data = parents(args)
    files = [Path(__file__),Path(memory.__file__),Path(previous.__file__),Path(run.__file__),
             ROOT/"analysis/mqr_jepa_frame_growth.py",ROOT/"analysis/mqr_jepa_frame_growth_protocol.md",
             ROOT/"test_mqr_jepa_frame_growth.py",ROOT/"test_mqr_jepa_frame_stream.py"]
    return dict(task=args.task,pilot=args.pilot,gpu=gpu,torch=str(torch.__version__),
                code={str(k.relative_to(ROOT)):sha(k) for k in files},
                base={k:sha(root/(k+".json")) for k in ("design","fit","choices","outcomes")},
                inputs=data.refs,methods=list(memory.KINDS),shadow=list(SHADOW),ridge=memory.RIDGE,
                terms=memory.LIMIT,writer=run.SEEDS[0])


def actors(report: dict, cache: Path, d: int) -> list:
    result = []
    for seed in run.SEEDS:
        params = report["models"]["ring"][str(seed)]
        step = params["selected"]
        given = fit.retrieve(cache/"ring"/str(seed)/(step+".npz"),params["candidates"][step]["weights"])
        model = value.ReturnMemory("ring",d).double().eval().requires_grad_(False)
        model.load_state_dict({k:run.cpu(v) for k,v in given.items()})
        result.append(model)
    return result


def start(data, label: str) -> tuple:
    """No t25 images or eligibility are loaded by this initial call."""
    original = data.first["batches"][label]
    old = run.src.load(data.inputs,label,original)
    past = run.standard(old["history"],np.asarray(data.cfg["scale"]))
    check(digest(past.reshape(len(past),1,-1))==original["log"]["inputs"]["action"],"Causal history mismatch")
    x = value.events(run.cpu(old["start"]),run.cpu(old["goal"]),run.cpu(old["paths"][:,0]),
                     run.cpu(past),run.cpu(old["requests"][:,:1]))
    return x,old


def observe(data, label: str, first: dict) -> tuple:
    """Read only the sensors, eligible rows and submitted nominal information after issue."""
    plan = data.last["batches"][label]
    camera = run.plan.get(data.proposals/(label+".npz"),plan["arrays"],
                          ("active","requests","paths","start","target"))
    ready = plan["logs"][5]
    hashes = data.first["batches"][label]["log"]["inputs"]["action"],ready.get("inputs",{}).get("action")
    x = run.descriptors(first,camera,np.asarray(data.cfg["scale"]),ready["slots"],hashes)
    rows = ready["slots"]
    end = run.cpu(first["paths"][rows,0,-1])
    seen,target,nominal = (run.cpu(camera[k][rows,5]) for k in ("start","target","paths"))
    return x,(end,seen,target,nominal)


def reward(data, label: str, indices: dict, live: np.ndarray) -> dict:
    """Environment-side gather after commitment. Every learner gets only its selected outcome."""
    truth = run.plan.get(data.cache/(label+".npz"),data.physical["batches"][label]["arrays"],("success",))
    y = truth["success"][live,5:]
    check(y.shape==(int(live.sum()),5) and set(indices)==set(memory.KINDS),"Wrong active response set")
    return {k:torch.from_numpy(y[np.arange(len(y)),a]) for k,a in indices.items()}


def readouts(models: list, x: run.Block, observation: tuple, innovation: torch.Tensor) -> torch.Tensor:
    end,seen,target,nominal = observation
    e = value.evidence(end+innovation,seen,target,nominal)
    return torch.stack([m(x.after,value.Support(x.memory,e)).probability for m in models])


def decision(probs: torch.Tensor, fallback: bool) -> torch.Tensor:
    a = value.select(probs)[0]
    return torch.zeros_like(a) if fallback else a


def masked(prior: torch.Tensor, plans: memory.Plans, depth: int, fallback: bool) -> dict:
    """Local changes to the current decision with all past feedback held fixed."""
    values = dict(mask=plans.scores[0],previous=plans.scores[max(0,depth-2)],
                  no_image=(prior+plans.correction[:,:,depth-1]).clamp(0.,1.),
                  no_value=plans.prospective[depth-1])
    return {k:run.array(decision(v,fallback)) for k,v in values.items()}


def state(bank: memory.FrameBank) -> dict:
    return {f"{name}-{j}-{member}":digest(run.array(getattr(r,member))) for name in ("vision","value")
            for j,r in enumerate(getattr(bank,name)) for member in ("gram","rhs")}


def paths(data: run.Inputs, pilot: int, weight: int):
    return [key for key,w,sl,view in run.split_batches(pilot,"diagnostic") if w==weight]


@torch.no_grad()
def play(cache: Path, args, models: list, data: run.Inputs, weight: int, fallback: bool,
         device: str = "cuda:0") -> dict:
    probe = torch.empty(0,device=device,dtype=torch.double)
    banks = {name:memory.FrameBank(name,probe) for name in memory.KINDS}
    result = {}
    for key in paths(data,args.pilot,weight):
        log,forecasts = {},{}
        early,old = start(data,key)
        # Lock all first-stage predictions before the first materialized replan is read.
        for name, bank in banks.items():
            u = memory.features(models[0],early,bank.rule.allocated,bank.style)[:,0]
            prediction = bank.issue(u.to(device))
            forecasts[name] = prediction
            arrays = dict(support=run.array(prediction.support),estimate=run.array(prediction.innovation))
            log[name] = dict(first=fit.retain(cache/key/(name+"-first.npz"),arrays,args.verify),
                             bytes=prediction.nbytes,rule=asdict(bank.rule),state=state(bank))
        x,observation = observe(data,key,old)
        check(torch.equal(x.nominal,early.base),"Late information in first-stage features")
        target = observation[1]-observation[0]
        prior = readouts(models,x,observation,torch.zeros_like(target))
        live = x.active.to(device)
        chosen = {}
        for name,bank in banks.items():
            forecast = forecasts[name]
            query = memory.features(models[0],x.after,bank.rule.allocated,bank.style)
            effects = [readouts(models,x,observation,p) for p in forecast.innovation[live].cpu().unbind(1)]
            p = bank.choose(live,query.to(device),torch.stack(effects).to(device),fallback)
            log[name]["pending_bytes"] = bank.pending_bytes
            chosen[name] = run.array(p.action)
            out = {k:run.array(v) for k,v in p._asdict().items()}
            if name=="grow":
                out.update(masked(prior.to(device),p,bank.rule.depth,fallback))
                out.update(single=run.array(decision(prior,fallback)),prior=run.array(prior))
            log[name]["second"] = fit.retain(cache/key/(name+"-second.npz"),out,args.verify)
        # This is the first point at which the selected rewards may be returned.
        selected = reward(data,key,chosen,run.array(x.active))
        for name,bank in banks.items():
            event = bank.commit(target.to(device),selected[name].to(device))
            log[name].update(event=event,next=state(bank),label=digest(run.array(selected[name])))
        result[key] = log
        print("Submitted frame choices",args.task,weight,key,flush=True)
    return result


def submit(args) -> None:
    gpu = fit.bind()
    root,cache = roots(args)
    spec = design(args,gpu)
    sim.save(root/"design.json",spec,args.verify)
    _,trained,report,_,data = parents(args)
    models = actors(report,trained,len(data.cfg["scale"][0]))
    signatures = [fit.hashes(m) for m in models]
    logs = {}
    for w in TRAIN:
        if paths(data,args.pilot,w):
            logs[str(w)] = play(cache,args,models,data,w,report["fallback"])
    check(signatures==[fit.hashes(m) for m in models] and design(args,gpu)==spec
          and sum(len(q) for q in logs.values())==(1 if args.pilot else 48),"Stream or writer changed")
    sim.write(root/"submitted.json",dict(design=sha(root/"design.json"),logs=logs),args.verify)
    print("Verified sequential frame submissions",args.task,flush=True)


if __name__=="__main__":
    submit(run.direction.options(__doc__))
