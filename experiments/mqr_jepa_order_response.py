"""Matched, energy-preserving order probes with the established 356-landmark online base."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_shadow_ring as prior
from mqr.jepa import order_response as order

old, save, sha = prior.old, prior.save, prior.sha
OUT,CACHE = prior.OUT.parent/"order",prior.CACHE.parent/"order"
SEED = 81073


def paths(pilot: int) -> tuple[Path, Path]:
    return (CACHE/f"pilot{pilot}",)*2 if pilot else (OUT,CACHE/"native")


def design(gpu: str) -> dict:
    manifest = prior.design(gpu)
    check(manifest==read(prior.OUT/"design.json"), "Changed earlier base")
    before = [prior.OUT/(f+".json") for f in ("submitted","scores")]
    for f in before:
        check(read(f.with_suffix(".verified.json"))==dict(record=sha(f)), "Unverified predecessor")
    files = [Path(__file__),Path(order.__file__), ROOT/"analysis/mqr_jepa_order_response.py",
             ROOT/"test_mqr_jepa_order_response.py", ROOT/"analysis/mqr_jepa_order_response_protocol.md",
             prior.OUT/"design.json",*before]
    return dict(gpu=gpu,code={**manifest["code"],**{str(p.relative_to(ROOT)):sha(p) for p in files}},
                base=356,penalty=1.,limit=order.LIMIT,methods=list(order.MODELS),primary="order",
                independent_permutation=SEED,scope="matched retrospective UR5 experiment",cap=prior.CAP)


def widths(task: str) -> tuple[int, int]:
    return (2,2) if task=="f25" else (3,4)


def costs(task: str, width: int) -> dict:
    """Apply the same per-head numeric budget as the reversible memory comparison."""
    d = order.shadow.CHANNELS[task][0]
    size = (4185920 if task=="f25" else 4214496)
    # Four scalars, learner clock, scale copy, dense normal equations.
    resident = 8*(6+width*(width+1))
    pending = 8*(d*(1+width)+1)
    return dict(base_limit=size, persistent_extra=resident, pending_row=pending,
                total_limit=size+resident+128*pending)


class Trial:
    def __init__(self, data: dict, task: str, start: int, stop: int):
        self.task,self.data = task,data
        support,self.blocks = old.schedule(data["starts"][:,0],start,stop)
        self.cap = old.threshold(old.tensor(data["raw"][support,25:])) if task=="policy" else None
        y = old.labels(data,support,task,self.cap)
        prefix,terms = old.inputs(data,support,task)
        self.scales = order.shadow.Scales.fit(prefix)
        self.chart,self.basis,self.base = prior.direct(prefix,terms,y,356)
        p,m = widths(task)
        self.readers = {key:order.Learner(p+(0 if key=="calibration" else m if key=="sum" else 2*m),
                                        self.scales.output(task)) for key in order.MODELS}
        self.cost = costs(task,p+2*m)
        check(self.cost["total_limit"]<=prior.CAP[task], "Unmatched head budget")
        self.rng = np.random.default_rng(SEED)
        self.values = {}

    def submit(self, i: int) -> dict:
        rows = self.blocks[i]
        check(self.base.rows==rows[0],"Out of order")
        prefix,terms = old.inputs(self.data,rows,self.task)
        b = self.base.submit(i,self.basis.features(self.chart.inputs(prefix,terms)))["online"]
        visual = self.task=="f25"
        extra = old.tensor(self.data["context"][rows,4]) if visual else None
        data = order.shadow.prepare(self.task,prefix,b,self.base.center,self.scales,extra)
        orbit = order.Orbit.create(self.task,b,self.scales.output(self.task),prefix.frames[:,-1] if visual else None)
        ids = torch.as_tensor(self.data["starts"][rows,0],device=b.device,dtype=torch.long)
        permutations = np.stack([self.rng.permutation(5) for _ in rows])
        perm = torch.tensor(permutations,device=b.device,dtype=torch.long)
        matrices = {k:order.features(self.task,data,k,perm) for k in self.readers}
        p,m = widths(self.task)
        flip = matrices["order"].clone()
        flip[...,p+m:] *= -1.
        zero = flip.clone()
        zero[...,p+m:] = 0.
        alternatives = dict(reverse=flip,zero=zero)
        alternatives.update({"same_"+k:matrices[k] for k in ("area","swap","time","no_error","permuted")})
        predictions = dict(base=b)
        for k,model in self.readers.items():
            out = model.submit(i,orbit,matrices[k],ids,alternatives if k=="order" else None)
            predictions[k] = out.pop("main")
            predictions.update(out)
        hashed = {}
        for name,v in predictions.items():
            z = v.cpu().numpy().copy()
            self.values.setdefault(name,[]).append(z)
            hashed[name] = digest(z)
        return dict(start=int(rows[0]),rows=len(rows),perm=digest(permutations),outputs=hashed)

    def reveal(self, i: int, record: dict) -> None:
        check(record["outputs"]=={k:digest(v[-1]) for k,v in self.values.items()}, "Uncommitted output")
        y = old.labels(self.data,self.blocks[i],self.task,self.cap)
        for model in self.readers.values():
            model.reveal(i,y)
        self.base.reveal(i,y)


@torch.inference_mode()
def collect(args) -> None:
    gpu = old.e1.bind_gpu()
    config = design(gpu)
    files,_ = prior.ep.previous.inventory(bool(args.pilot))
    root,cache = paths(args.pilot)
    save(root/"design.json",config,args.verify)
    start,end = (68,80) if args.pilot else (80,136)
    streams = {}
    for view in old.prior.VIEWS:
        for w in TRAIN:
            name = f"{view}-s{w}"
            data = old.combine(old.prior.load(gpu,view,w,files))
            streams[name] = {t:Trial(data,t,start,end) for t in prior.TASKS}
            if args.pilot:
                break
        if args.pilot:
            break
    chain = [sha(root/"design.json")]
    for i in range((end-start)//4):
        group = {name:{k:runner.submit(i) for k,runner in both.items()} for name,both in streams.items()}
        file = root/f"group-{i:02}.json"
        save(file,dict(previous=chain[-1],cells=group),args.verify)
        chain.append(sha(file))
        for name,both in streams.items():
            for k,runner in both.items():
                runner.reveal(i,group[name][k])
        print("Submitted order group",i,flush=True)
    cells = {}
    for name,group in streams.items():
        prior.ep.continuity(group["f25"].data)
        cells[name] = {}
        for task,runner in group.items():
            predictions = {k:np.concatenate(v) for k,v in runner.values.items()}
            info = old.prior.fit.retain(cache/f"{name}-{task}.npz",predictions,args.verify)
            cells[name][task] = dict(arrays=info,cost=runner.cost)
    check(design(gpu)==config,"Protocol changed")
    file = root/"submitted.json"
    save(file,dict(pilot=args.pilot,chain=chain,cells=cells),args.verify)
    if args.verify:
        save(file.with_suffix(".verified.json"),dict(record=sha(file)),False)
    print("Verified order forecasts",len(cells),flush=True)


if __name__=="__main__":
    collect(prior.ep.options())
