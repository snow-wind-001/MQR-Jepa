"""Causal UR5 replay with per-window association and a past-only streaming readout."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_transport as prior
from mqr.jepa import local_association as model

old, sha, save = prior.old, prior.sha, prior.save
OUT, CACHE = prior.OUT.parent/"association",prior.CACHE.parent/"association"
HEADS = ("policy","f25")


def paths(pilot: int) -> tuple[Path,Path]:
    return (CACHE/f"pilot{pilot}",)*2 if pilot else (OUT,CACHE/"native")


def design(gpu: str) -> dict:
    parent = prior.design(gpu)
    check(read(prior.OUT/"design.json")==parent, "Changed transport inputs")
    records = [prior.OUT/(s+".json") for s in ("scores","submitted","effect")]
    for file in records:
        check(read(file.with_suffix(".verified.json"))==dict(record=sha(file)),"Missing prior audit")
    files = [Path(__file__),Path(model.__file__),Path(prior.__file__),Path(old.__file__),
             ROOT/"analysis/mqr_jepa_local_association.py", ROOT/"analysis/mqr_jepa_recording.py",
             ROOT/"analysis/mqr_jepa_local_association_protocol.md", ROOT/"analysis/mqr_jepa_transport.py",
             ROOT/"mqr/jepa/recording_memory.py",ROOT/"mqr/jepa/temporal_trust.py",
             ROOT/"mqr/jepa/orthogonal_innovation.py",ROOT/"test_mqr_jepa_local_association.py",
             old.OUT/"submitted.json",old.OUT/"scores.json",*records]
    return dict(gpu=gpu,code={**parent["code"],**{str(p.relative_to(ROOT)):sha(p) for p in files}},
                heads=list(HEADS),methods=list(model.MODES),main="ring",gain=model.GAIN,
                penalty=model.REGULARIZATION,weights=list(TRAIN),cameras=list(old.prior.VIEWS),
                batches=14,episode_count=136,support=80,scope="recorded conditional prediction only")


class Trial(prior.earlier.Trial):
    """No state, goal or proposed command is shared between the two predictors."""

    def __init__(self, data: dict, start: int, stop: int):
        self.data = data
        rows,self.blocks = old.schedule(data["starts"][:,0],start,stop)
        self.support = len(rows)
        past = prior.earlier.prefix(data,rows)
        future = old.tensor(data["raw"][rows,25:])
        self.cap = old.threshold(future)
        goal = old.tensor(data["z"][rows,10])
        fitted = old.labels(data,rows,"policy",self.cap)
        self.policy = model.AssociationHead("policy",past,(goal,),fitted)
        self.vision = model.AssociationHead("f25",past,(future,old.tensor(data["context"][rows])),goal)
        self.outputs = {head:{} for head in HEADS}

    def plan(self, batch: int) -> dict:
        rows = self.blocks[batch]
        check(all(len(h.readouts["ring"].x)==rows[0] for h in (self.policy,self.vision)),
              "Partial previous block")
        y = self.policy.submit(batch,prior.earlier.prefix(self.data,rows),old.tensor(self.data["z"][rows,10]))
        return self.record("policy",batch,y)

    def predict(self, batch: int, plans: dict) -> dict:
        self.verify_record("policy",plans)
        rows = self.blocks[batch]
        y = self.vision.submit(batch,prior.earlier.prefix(self.data,rows),
                               old.tensor(self.data["raw"][rows,25:]),old.tensor(self.data["context"][rows]))
        return self.record("f25",batch,y)

    def reveal(self, batch: int, plans: dict, forecasts: dict) -> None:
        self.verify_record("policy",plans)
        self.verify_record("f25",forecasts)
        rows = self.blocks[batch]
        self.policy.reveal(batch,old.labels(self.data,rows,"policy",self.cap))
        self.vision.reveal(batch,old.tensor(self.data["z"][rows,10]))

    def store(self, cache: Path, name: str, verify: bool) -> dict:
        prior.earlier.prior.prior.ep.continuity(self.data)
        files, costs = {}, {}
        for head,learner in zip(HEADS,(self.policy,self.vision),strict=True):
            check(learner.current is None and learner.index==len(self.blocks),"Partial trial")
            arrays = {k:np.concatenate(v) for k,v in self.outputs[head].items()}
            files[head] = old.prior.fit.retain(cache/f"{name}-{head}.npz",arrays,verify)
            costs[head] = learner.primary_bytes
        return dict(files=files,support=self.support,rows=len(self.data["z"]),cap=float(self.cap),
                    primary_bytes=costs)


@torch.inference_mode()
def collect(args) -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    gpu = old.e1.bind_gpu()
    torch.use_deterministic_algorithms(True)
    spec = design(gpu)
    root,cache = paths(args.pilot)
    save(root/"design.json",spec,args.verify)
    files,_ = prior.earlier.prior.prior.ep.previous.inventory(bool(args.pilot))
    start,stop = (68,80) if args.pilot else (80,136)
    streams = {}
    for view in old.prior.VIEWS:
        for weight in TRAIN:
            if not args.pilot or not streams:
                info = old.combine(old.prior.load(gpu,view,weight,files))
                streams[f"{view}-s{weight}"] = Trial(info,start,stop)
    chain = [sha(root/"design.json")]
    for batch in range((stop-start)//4):
        plans = {k:t.plan(batch) for k,t in streams.items()}
        path = root/f"group-{batch:02}-policy.json"
        save(path,dict(previous=chain[-1],cells=plans),args.verify)
        chain.append(sha(path))
        predictions = {k:t.predict(batch,plans[k]) for k,t in streams.items()}
        path = root/f"group-{batch:02}-f25.json"
        save(path,dict(previous=chain[-1],cells=predictions),args.verify)
        chain.append(sha(path))
        for k,t in streams.items():
            t.reveal(batch,plans[k],predictions[k])
        print("Committed and then updated both heads",batch,flush=True)
    cells = {k:t.store(cache,k,args.verify) for k,t in streams.items()}
    check(spec==design(gpu),"Changed protocol or source")
    path = root/"submitted.json"
    save(path,dict(pilot=args.pilot,cells=cells,chain=chain),args.verify)
    if args.verify:
        save(path.with_suffix(".verified.json"),dict(record=sha(path)),False)
    print("Verified local associations",len(cells),flush=True)


if __name__=="__main__":
    collect(prior.options())
