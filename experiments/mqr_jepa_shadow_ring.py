"""Prequential residual control over a fixed UR5 readout with optional memory growth."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_episode_history as ep
from mqr.jepa import shadow_ring as unit

old, save, sha = ep.old, ep.save, ep.sha
OUT, CACHE = ep.OUT.parent/"shadow", ep.CACHE.parent/"shadow"
WIDTH = {"f25":449, "policy":395}
CAP = {"f25":5957144, "policy":4933784}
CONTROLS = ("fixed", *unit.ABLATIONS, "sham")
PAIRED = tuple("paired_"+k for k in (*unit.ABLATIONS,"shuffle"))
TASKS = ep.TASKS


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        return (CACHE/f"pilot{pilot}",)*2
    return OUT, CACHE/"native"


def design(gpu: str) -> dict:
    parent = ep.design(gpu)
    check(parent==read(ep.OUT/"design.json"), "Changed episode study")
    previous = [ep.OUT/(k+".json") for k in ("submitted","scores")]
    for path in previous:
        check(read(path.with_suffix(".verified.json"))==dict(record=sha(path)), "Unverified initial readout")
    files = [Path(__file__), Path(unit.__file__), ROOT/"analysis/mqr_jepa_shadow_ring.py",
             ROOT/"analysis/mqr_jepa_shadow_ring_protocol.md", ROOT/"test_mqr_jepa_shadow_ring.py",
             ep.OUT/"design.json", *previous]
    return dict(gpu=gpu, code={**parent["code"], **{str(p.relative_to(ROOT)):sha(p) for p in files}},
                models=list((*CONTROLS,*PAIRED)), views=list(old.prior.VIEWS), weights=list(TRAIN), tasks=list(TASKS),
                batch=4, first=80, stop=136, cap=CAP, width=WIDTH, base=356, penalty=unit.PENALTY,
                gate=[unit.MIN_ALIGNMENT,unit.MIN_GAIN,unit.HORIZON], scope="retrospective UR5 replay")


def direct(visible: old.memory.Prefix, terms: tuple, y: torch.Tensor, width: int) -> tuple:
    """Reuse the fixed chart and the same landmark permutation at any registered width."""
    chart = ep.memory.compact.Chart.fit(visible,terms,"none")
    x = chart.inputs(visible,terms)
    ids = np.random.default_rng(ep.previous.SEED).permutation(len(y))[:width]
    check(len(ids)==width, "Not enough support rows")
    anchors = x[torch.as_tensor(ids,device=y.device)]
    cov = old.memory.kernel(anchors,anchors)
    cov.diagonal().add_(ep.memory.compact.JITTER)
    mapping = ep.memory.compact.Dictionary(anchors,torch.linalg.cholesky(cov))
    phi = mapping.features(x)
    model = WideReadout(phi,y)
    return chart,mapping,model


class WideReadout(ep.memory.Readout):
    """Retain the bounded parent update, accepting extra comparator landmarks."""
    def __init__(self, features: torch.Tensor, y: torch.Tensor):
        old.memory._finite(features,y)
        check(len(features)==len(y) and features.size(1) in (356,*WIDTH.values()),"Unexpected width")
        self.center = y.mean(0)
        self.gram = features.T@features
        self.gram.diagonal().add_(ep.memory.compact.PENALTY)
        self.cross = features.T@(y-self.center)
        self.rows = len(y)
        self.round = 0
        self.pending = None


class Stream:
    """One view/weight/output. The other streams are synchronized by the outer driver."""
    def __init__(self, data: dict, task: str, start: int, end: int):
        self.data, self.task = data,task
        support,self.groups = old.schedule(data["starts"][:,0], start,end)
        self.cap = old.threshold(old.tensor(data["raw"][support,25:])) if task=="policy" else None
        y = old.labels(data,support,task,self.cap)
        prefix,terms = old.inputs(data,support,task)
        self.scales = unit.Scales.fit(prefix)
        self.scale = self.scales.output(task)
        self.bases = {k:direct(prefix,terms,y,width) for k,width in (("base",356),("wider",WIDTH[task]))}
        self.frozen = self.bases["base"][2].coefficients()
        self.models = {k:unit.ReversibleRing(task,self.scale,preallocate=k!="growth",
                       mode=k if k in unit.ABLATIONS else "ring") for k in ("growth", *CONTROLS)}
        for name in PAIRED:
            mode = name.removeprefix("paired_")
            self.models[name] = unit.ReversibleRing(task,self.scale,mode=mode if mode!="shuffle" else "ring")
        costs = {k:a.nbytes+b.nbytes+c.nbytes+8*(int(task=="policy")+128*len(c.gram))
                 for k,(a,b,c) in self.bases.items()}
        check(costs["base"]+unit.residual_bytes(task)[1]==CAP[task] and costs["wider"]<=CAP[task],
              "Unmatched upper bounds")
        self.log = dict(cap=None if self.cap is None else float(self.cap), costs=costs,
                        scales={k:float(v) for k,v in vars(self.scales).items()}, batches=[])
        self.output = {}

    def submit(self, step: int) -> dict:
        rows = self.groups[step]
        visible, terms = old.inputs(self.data, rows, self.task)
        ids = torch.tensor(self.data["starts"][rows,0], dtype=torch.long, device=self.scale.device)
        preds = {}
        for k,(chart,basis,reg) in self.bases.items():
            check(reg.rows==rows[0] and reg.round==step, "Future training examples")
            features = basis.features(chart.inputs(visible,terms))
            preds[k] = reg.submit(step,features)["online"]
            if k=="base":
                preds["frozen"] = features@self.frozen+reg.center
        fields = unit.prepare(self.task,visible,preds["base"],self.bases["base"][2].center,self.scales,
                              old.tensor(self.data["context"][rows,4]) if self.task=="f25" else None)
        states = {}
        active = self.models["growth"].enabled
        for k,model in self.models.items():
            issued = model.submit(step,preds["base"],fields,ids,diagnose=k=="growth")
            if k=="growth":
                preds.update(issued)
                preds["paired_ema"] = issued["ema"] if active else preds["base"]
            elif k in PAIRED:
                check(model.born==self.models["growth"].born,"Changed matched start")
                preds[k] = issued["ring"] if active else preds["base"]
                preds["trial_"+k] = issued["ring"]
            else:
                preds[k] = issued["ring"]
                if k=="fixed":
                    preds.update(fixed_gated=issued["online"],fixed_ema=issued["ema"])
                    preds["paired_fixed"] = issued["ring"] if active else preds["base"]
            allocated = model.born is not None
            resident,bound = unit.residual_bytes(self.task,allocated)
            check(resident+model.pending_bytes<=bound,"Uncharged pending features")
            states[k] = dict(enabled=model.enabled,born=model.born,pending=model.pending_bytes)
        record = {}
        for name,value in preds.items():
            array = value.cpu().numpy().copy()
            check(np.isfinite(array).all(), "Nonfinite submission")
            record[name] = digest(array)
            self.output.setdefault(name,[]).append(array)
        return dict(step=step, start=int(rows[0]), n=len(rows), states=states, commitments=record)

    def reveal(self, step: int, receipt: dict) -> None:
        rows = self.groups[step]
        check(receipt["step"]==step and receipt["commitments"]=={
              k:digest(v[-1]) for k,v in self.output.items()}, "Uncommitted outcome")
        target = old.labels(self.data,rows,self.task,self.cap)
        ids = torch.tensor(self.data["starts"][rows,0],dtype=torch.long,device=target.device)
        order = old.memory.permute_targets(ids)
        changes = {}
        for k,model in self.models.items():
            changes[k] = model.reveal(step,target[order] if k=="sham" else target,
                                      shuffle_memory=k=="paired_shuffle")
        for _,_,learner in self.bases.values():
            learner.reveal(step,target)
        self.log["batches"].append(dict(**receipt, feedback=changes))


@torch.inference_mode()
def main(args) -> None:
    gpu = old.e1.bind_gpu()
    config = design(gpu)
    archive,_ = ep.previous.inventory(bool(args.pilot))
    root,cache = paths(args.pilot)
    save(root/"design.json",config,args.verify)
    start,end = (68,80) if args.pilot else (80,136)
    streams = {}
    for view in old.prior.VIEWS:
        for w in TRAIN:
            key = f"{view}-s{w}"
            data = old.combine(old.prior.load(gpu,view,w,archive))
            check(len(data["starts"])==(558 if args.pilot else 909),"Different recording")
            streams[key] = {t:Stream(data,t,start,end) for t in TASKS}
            if args.pilot:
                break
        if args.pilot:
            break
    anchor = sha(root/"design.json")
    chain = []
    for step in range((end-start)//4):
        receipts = {k:{t:m.submit(step) for t,m in group.items()} for k,group in streams.items()}
        batch = root/f"batch-{step:02}.json"
        save(batch,dict(previous=anchor,step=step,cells=receipts),args.verify)
        anchor = sha(batch)
        chain.append(anchor)
        for k,group in streams.items():
            for t,m in group.items():
                m.reveal(step,receipts[k][t])
        print("Submitted and revealed group",step,flush=True)
    records = {}
    for k,group in streams.items():
        ep.continuity(group["f25"].data)
        records[k] = {}
        for t,stream in group.items():
            values = {name:np.concatenate(parts) for name,parts in stream.output.items()}
            arrays = old.prior.fit.retain(cache/f"{k}-{t}.npz",values,args.verify)
            records[k][t] = dict(arrays=arrays,**stream.log)
    check(config==design(gpu) and len(records)==(1 if args.pilot else 6), "Changed protocol")
    path = root/"submitted.json"
    save(path,dict(design=sha(root/"design.json"),cells=records,chain=chain,pilot=args.pilot),args.verify)
    if args.verify:
        save(path.with_suffix(".verified.json"),dict(record=sha(path)),False)
    print("Verified shadow outputs",len(records),len(chain),flush=True)


if __name__=="__main__":
    main(ep.options())
