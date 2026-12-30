"""Commit individual action choices for the single-innovation, shared-prefix control study."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_directional_memory as direction
from experiments import mqr_jepa_secant_finish as finish
from mqr.jepa import return_memory as net

src, sha, sim, plan = finish.src, finish.sha, finish.sim, finish.plan
fit, array, cpu = direction.training, direction.array, direction.cpu
SEEDS, STEPS = direction.SEEDS, direction.STEPS
METHODS = (*net.KINDS,*net.TESTS)
FAMILY = ("local","direct","frozen","static","constant","swap","reset","mismatch","plane",
          "sum","gru","fifo","history")


class Block(NamedTuple):
    nominal: torch.Tensor
    changes: torch.Tensor
    query: torch.Tensor
    alternatives: torch.Tensor
    memory: torch.Tensor
    evidence: torch.Tensor
    active: torch.Tensor

    @property
    def before(self) -> net.Events:
        return net.Events(self.nominal,self.changes)

    @property
    def after(self) -> net.Events:
        return net.Events(self.query,self.alternatives)

    @property
    def support(self) -> net.Support:
        return net.Support(self.memory,self.evidence)


class Targets(NamedTuple):
    first: torch.Tensor
    last: torch.Tensor


def roots(args) -> tuple[Path, Path]:
    if args.pilot:
        path = src.CACHE/f"returns{args.pilot}"/args.task
        return path,path/"cache"
    root,cache = finish.roots(args)
    return root/"return",cache/"return"


class Inputs(NamedTuple):
    cfg: dict
    inputs: Path
    first: dict
    proposals: Path
    last: dict
    cache: Path
    physical: dict
    refs: dict


def parents(args) -> Inputs:
    opts = argparse.Namespace(task=args.task,pilot=int(bool(args.pilot)),nvidia=False)
    folder, raw = finish.roots(opts)
    cfg, inputs, first = sim.inputs(opts)
    _, _, _, source, proposed, book = finish.context(opts)
    physical = read(folder/"submitted.json")
    verified = read(folder/"audit.json")
    check(read(folder/"design.json")==finish.design(opts)
          and physical["design"]==sha(folder/"design.json")
          and verified["submitted"]==sha(folder/"submitted.json")
          and physical["batches"].keys()==verified["batches"].keys()==cfg["weights"].keys(),
          "Unverified simulator responses")
    if not args.pilot:
        for tag in ("submitted","audit"):
            check(read(folder/(tag+".verified.json"))==dict(record=sha(folder/(tag+".json"))),
                  "Incomplete replays")
    refs = dict(design=physical["design"],outcomes=verified["submitted"],audit=sha(folder/"audit.json"),
                plans=sha(source/"submitted.json"),inputs=first["design"])
    return Inputs(cfg,inputs,first,proposed,book,raw,physical,refs)


def design(args, gpu: str) -> dict:
    data = parents(args)
    files = [Path(__file__),Path(net.__file__),Path(net.nominal.__file__),Path(fit.__file__),
             Path(direction.__file__),Path(finish.__file__),ROOT/"mqr/jepa/zero_fusion.py",
             ROOT/"test_mqr_jepa_return_memory.py",ROOT/"test_mqr_jepa_return_fit.py",
             ROOT/"analysis/mqr_jepa_return_memory_protocol.md",ROOT/"analysis/mqr_jepa_return_memory.py",
             ROOT/"analysis/mqr_jepa_directional_memory.py"]
    return dict(task=args.task,pilot=args.pilot,gpu=gpu,torch=str(torch.__version__),parents=data.refs,
                code={str(p.relative_to(ROOT)):sha(p) for p in files},steps=list(STEPS),seeds=list(SEEDS),
                methods=list(METHODS),family=list(FAMILY),width=net.WIDTH,margin=net.MARGIN,
                scales=data.cfg["scale"],weights=data.cfg["weights"])


def standard(u: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Replicate the release's two in-place FP32 operations, including after de-standardization."""
    v = u.copy()
    check(u.dtype==np.float32 and scale.shape==(2,u.shape[-1]) and np.isfinite(u).all()
          and (scale[1]>0).all(),"Invalid primitive command")
    v -= scale[0]
    v /= scale[1]
    return v


def descriptors(old: dict, new: dict, scale: np.ndarray, slots: list, hashes: tuple) -> Block:
    """No outcomes or second-leg measurements. The corrected camera solve is always slot five."""
    eligible = new["active"][:,5]
    check(np.array_equal(eligible,new["active"][:,0]) and np.all(new["active"][:,5:]==eligible[:,None])
          and np.flatnonzero(eligible).tolist()==slots,"Wrong continuation set")
    past = standard(old["history"],scale)
    check(digest(past.reshape(len(past),1,-1))==hashes[0],"Changed initial history")
    event = net.events(cpu(old["start"]),cpu(old["goal"]),cpu(old["paths"][:,0]),cpu(past),cpu(old["requests"]))
    # Only actual Direct survivors can be used, so the entire nominal first request was issued.
    x = event.base[eligible]
    if not slots:
        check(hashes[1] is None,"Unexpected history for a finished batch")
        return Block(*event,x,event.delta[:0],x,x.new_zeros((0,7)),torch.from_numpy(eligible))
    actual = standard(old["commands"][eligible,0,-5:],scale)
    check(digest(actual.reshape(len(x),1,-1))==hashes[1],"Changed second action history")
    observed,goal,path = (cpu(new[k][eligible,5]) for k in ("start","target","paths"))
    second = net.events(observed,goal,path,cpu(actual),cpu(new["requests"][eligible,5:]))
    innovation = net.evidence(cpu(old["paths"][eligible,0,-1]),observed,goal,path)
    return Block(*event,*second,x,innovation,torch.from_numpy(eligible))


def material(data: Inputs, key: str) -> tuple:
    receipt = data.first["batches"][key]
    first = src.load(data.inputs,key,receipt)
    entry = data.last["batches"][key]
    fields = ("active","start","target","paths","requests")
    last = plan.get(data.proposals/(key+".npz"),entry["arrays"],fields)
    detail = entry["logs"][5]
    hashes = receipt["log"]["inputs"]["action"],detail.get("inputs",{}).get("action")
    return first,last,np.asarray(data.cfg["scale"]),detail["slots"],hashes


def split_batches(pilot: int, split: str):
    check(split in dict(src.PARTS),"Invalid return split")
    for key,w,s in src.batches(bool(pilot)):
        if pilot or key.startswith(split+"-"):
            view = (slice(0,12) if split=="fit" else slice(12,16)) if pilot and split!="diagnostic" else slice(None)
            yield key,w,s,view


def dataset(data: Inputs, pilot: int, split: str) -> tuple[Block, Targets | None]:
    comp,labels = [],[]
    for key,_,_,view in split_batches(pilot,split):
        first,last,*rest = material(data,key)
        x = descriptors(first,last,*rest)
        keep = torch.zeros_like(x.active)
        keep[view] = True
        live = keep[x.active]
        comp.append(Block(*(v[keep] for v in x[:2]),*(v[live] for v in x[2:6]),x.active[keep]))
        if split!="diagnostic":
            outcome = plan.get(data.cache/(key+".npz"),data.physical["batches"][key]["arrays"],("success",))
            # First hits are already known through the committed eligible sets, not t50 labels.
            a = (~last["active"][:,:5])[view]
            b = outcome["success"][view,5:][~a[:,0]]
            labels.append(Targets(torch.from_numpy(a),torch.from_numpy(b)))
    combined = Block(*(torch.cat(v) for v in zip(*comp,strict=True)))
    check(len(combined.nominal)==(dict(src.PARTS)[split] if not pilot else
          dict(fit=12,validation=4,diagnostic=16)[split]) and len(combined.query)==int(combined.active.sum()),
          "Changed split or candidate eligibility")
    targets = Targets(*(torch.cat(v) for v in zip(*labels,strict=True))) if labels else None
    return combined,targets


def parts(model: net.ReturnMemory, data: tuple) -> torch.Tensor:
    x,y = data
    first = net.loss(model(x.before).probability,y.first)
    if len(x.query):
        second = net.loss(model(x.after,x.support).probability,y.last)
    else:
        second = first.new_zeros(())
    return torch.stack((first,second,.25*first+second))


def optimize(cache: Path, kind: str, seed: int, train: tuple, valid: tuple, args) -> dict:
    x,_ = train
    check(x.query.device==torch.device("cuda:0"),"Fitting requires physical GPU 0")
    torch.manual_seed(seed)
    model = net.ReturnMemory(kind,x.changes.shape[-1]//5).cuda()
    model.standardize(torch.cat((x.nominal,x.query)))
    initial = fit.hashes(model)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01,foreach=False)
    checkpoints, trace = {}, []
    steps = (1,2) if args.pilot else STEPS
    for i in range(1,steps[-1]+1):
        optimizer.zero_grad(set_to_none=True)
        terms = parts(model,train)
        terms[-1].backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),2.,foreach=False)
        optimizer.step()
        trace.append(torch.cat((terms.detach(),norm.detach()[None])))
        if i in steps:
            with torch.inference_mode():
                model.eval()
                value = array(parts(model,valid))
                weights = fit.retain(cache/f"{i}.npz",fit.state(model),args.verify)
                checkpoints[str(i)] = dict(terms=value.tolist(),weights=weights)
                model.train()
    trace = array(torch.stack(trace))
    check(np.isfinite(trace).all() and all(np.isfinite(v["terms"]).all() for v in checkpoints.values()),
          "Nonfinite return measurement")
    return dict(initial=initial,parameters=sum(p.numel() for p in model.parameters()),
                candidates=checkpoints,selected=min(checkpoints,key=lambda j:checkpoints[j]["terms"][-1]),
                trace=digest(trace),first=trace[0].tolist(),last=trace[-1].tolist())


def fingerprints(x: tuple) -> list:
    return [digest(array(t)) for t in x]


def train_all(data: Inputs, cache: Path, args) -> dict:
    info,parts_gpu = {},[]
    for tag in ("fit","validation"):
        x,y = dataset(data,args.pilot,tag)
        info[tag] = dict(input=fingerprints(x),labels=fingerprints(y),active=len(x.query))
        parts_gpu.append((direction.move(x),direction.move(y)))
    models = {}
    for kind in net.KINDS:
        models[kind] = {str(seed):optimize(cache/kind/str(seed),kind,seed,*parts_gpu,args)
                        for seed in SEEDS}
        print("Checked episodic value model",args.task,kind,flush=True)
    return dict(models=models,inputs=info,fallback=info["fit"]["active"]==0)


@torch.inference_mode()
def submit(x: Block, report: dict, cache: Path, verify: bool) -> dict:
    methods = {}
    for name in METHODS:
        kind,change = (name,"keep") if name in net.KINDS else ("ring",name)
        responses = []
        for seed in SEEDS:
            key = str(seed)
            choice = report["models"][kind][key]
            selected = choice["selected"]
            values = fit.retrieve(cache/kind/key/(selected+".npz"),choice["candidates"][selected]["weights"])
            model = net.ReturnMemory(kind,x.changes.size(-1)//5).double().eval()
            model.load_state_dict({k:cpu(v) for k,v in values.items()})
            responses.append(model(x.after,x.support,change))
        ans = net.Response(*(torch.stack(t) for t in zip(*responses,strict=True)))
        selected,scores = net.select(ans.probability)
        action = torch.zeros(len(x.nominal),dtype=torch.long)
        if not report["fallback"]:
            action[x.active] = selected
        store = dict(action=array(action),scores=array(scores),**{k:array(v) for k,v in ans._asdict().items()})
        methods[name] = fit.retain(cache/(name+".npz"),store,verify)
    return dict(input=fingerprints(x),methods=methods)


def reference(data: Inputs, pilot: int) -> dict:
    """The alternative JEPA ordering uses four extra rollouts and is never passed to the readouts."""
    result = []
    for key,_,_,_ in split_batches(pilot,"diagnostic"):
        _,new,*_ = material(data,key)
        target = new["target"][:,5].astype(float)
        path = new["paths"][:,5:,-1].astype(float)
        gap = np.square(path-target[:,None]).mean(-1)
        result.extend(np.argmin(gap,axis=1).tolist())
    return dict(jepa=result,local=[0]*len(result))


def run(args) -> None:
    gpu = fit.bind()
    root,cache = roots(args)
    spec = design(args,gpu)
    sim.save(root/"design.json",spec,args.verify)
    data = parents(args)
    report = train_all(data,cache,args)
    sim.write(root/"fit.json",dict(design=sha(root/"design.json"),**report),args.verify)
    x,y = dataset(data,args.pilot,"diagnostic")
    check(y is None,"Outcomes supplied to return policy")
    outputs = submit(x,report,cache,args.verify)
    outputs.update(fit=sha(root/"fit.json"),baselines=reference(data,args.pilot))
    check(design(args,gpu)==spec,"Input changes")
    sim.write(root/"choices.json",outputs,args.verify)
    print("Verified episodic value submissions",args.task,len(x.nominal),flush=True)


if __name__=="__main__":
    run(direction.options(__doc__))
