"""Commit inverse proposals before the conditional forecasts for each UR5 recording batch."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_order_response as prior
from mqr.jepa import reciprocal as model

old, save, sha = prior.old, prior.save, prior.sha
OUT, CACHE = prior.OUT.parent/"reciprocal", prior.CACHE.parent/"reciprocal"
MODES = (*model.MODES, *model.INTERVENTIONS)


def paths(pilot: int) -> tuple[Path, Path]:
    return (CACHE/f"pilot{pilot}",)*2 if pilot else (OUT, CACHE/"native")


def design(gpu: str) -> dict:
    parent = prior.design(gpu)
    check(parent == read(prior.OUT/"design.json"), "Changed reference study")
    before = [prior.OUT/(k+".json") for k in ("submitted","scores")]
    for path in before:
        check(read(path.with_suffix(".verified.json")) == dict(record=sha(path)), "Unverified reference")
    files = [Path(__file__), Path(model.__file__), ROOT/"analysis/mqr_jepa_reciprocal.py",
             ROOT/"test_mqr_jepa_reciprocal.py", ROOT/"analysis/mqr_jepa_reciprocal_protocol.md",
             prior.OUT/"design.json", *before]
    return dict(gpu=gpu, code={**parent["code"],**{str(p.relative_to(ROOT)):sha(p) for p in files}},
                views=list(old.prior.VIEWS), weights=list(TRAIN), modes=list(MODES), primary="ring",
                first=80, stop=136, group=4, penalty=1., precision_floor=1.e-6, shrinkage=.5,
                scope="paired retrospective recording replay, no robot commands issued")


def prefix(data: dict, rows: np.ndarray) -> model.Prefix:
    return model.Prefix(old.tensor(data["z"][rows,:6]), old.tensor(data["raw"][rows,:25]),
                        old.tensor(data["one_step"][rows]))


class Trial:
    """Separate inverse, forward and update calls across models and views."""

    def __init__(self, data: dict, start: int, stop: int):
        self.data = data
        support, self.blocks = old.schedule(data["starts"][:,0],start,stop)
        p = prefix(data,support)
        commands = old.tensor(data["raw"][support,25:])
        actual = old.tensor(data["z"][support,10])
        self.learners = {k:model.Response(p,commands,actual,k if k in model.MODES else "ring") for k in MODES}
        self.outputs = {"policy":{}, "f25":{}}
        self.support = len(support)

    def record(self, head: str, batch: int, outputs: dict) -> dict:
        hashes = {}
        for k,y in outputs.items():
            a = y.flatten(1).cpu().numpy().copy()
            self.outputs[head].setdefault(k,[]).append(a)
            hashes[k] = digest(a)
        ix = self.blocks[batch]
        return dict(head=head, start=int(ix[0]), rows=len(ix), ids=digest(self.data["starts"][ix]),
                    outputs=hashes)

    def plan(self, batch: int) -> dict:
        rows = self.blocks[batch]
        p = prefix(self.data,rows)
        goal = old.tensor(self.data["z"][rows,10])
        proposed, gain, gram = {}, {}, {}
        for k,learner in self.learners.items():
            check(learner.rows == (self.support if k=="frozen" else rows[0]), "Incomplete prefix")
            change = k if k in ("off","reorder") else "keep"
            proposed[k], base, err = learner.plan(batch,p,goal,change=change)
            if k=="ring":
                proposed["prior"] = base
            elif k!="frozen":
                check(torch.equal(base,proposed["prior"]), "Changed action prior")
            gain[k] = float(learner.params.gain)
            gram[k] = float(err)
        return dict(self.record("policy",batch,proposed), gain=gain, gram=gram)

    def verify_record(self, head: str, record: dict) -> None:
        check(record["head"]==head and record["outputs"]=={k:digest(v[-1])
              for k,v in self.outputs[head].items()}, "Changed after submission")

    def predict(self, batch: int, plans: dict) -> dict:
        self.verify_record("policy",plans)
        commands = old.tensor(self.data["raw"][self.blocks[batch],25:])
        estimates = {k:r.predict(batch,commands) for k,r in self.learners.items()}
        return self.record("f25",batch,estimates)

    def reveal(self, batch: int, plans: dict, predictions: dict) -> None:
        self.verify_record("policy",plans)
        self.verify_record("f25",predictions)
        observed = old.tensor(self.data["z"][self.blocks[batch],10])
        for k,learner in self.learners.items():
            learner.update(batch,observed,learn=k!="frozen")
        ring = self.learners["ring"]
        for other in ("off","reorder"):
            branch = self.learners[other]
            check(torch.equal(ring.gram,branch.gram) and all(torch.equal(a,b)
                  for a,b in zip(ring.params,branch.params,strict=True)), "Intervention affected training")

    def store(self, cache: Path, label: str, verify: bool) -> dict:
        prior.prior.ep.continuity(self.data)
        files = {}
        for task,outputs in self.outputs.items():
            arrays = {k:np.concatenate(v) for k,v in outputs.items()}
            files[task] = old.prior.fit.retain(cache/f"{label}-{task}.npz",arrays,verify)
        return dict(files=files, numerical_bytes=self.learners["ring"].nbytes,
                    support=self.support, rows=self.learners["ring"].rows)


@torch.inference_mode()
def collect(args) -> None:
    gpu = old.e1.bind_gpu()
    config = design(gpu)
    files,_ = prior.prior.ep.previous.inventory(bool(args.pilot))
    root,cache = paths(args.pilot)
    save(root/"design.json",config,args.verify)
    start,end = (68,80) if args.pilot else (80,136)
    streams = {}
    for view in old.prior.VIEWS:
        for weight in TRAIN:
            name = f"{view}-s{weight}"
            data = old.combine(old.prior.load(gpu,view,weight,files))
            streams[name] = Trial(data,start,end)
            if args.pilot:
                break
        if args.pilot:
            break
    chain = [sha(root/"design.json")]
    for i in range((end-start)//4):
        decisions = {}
        for head in ("policy","f25"):
            group = {key:t.plan(i) if head=="policy" else t.predict(i,decisions["policy"][key])
                     for key,t in streams.items()}
            path = root/f"group-{i:02}-{head}.json"
            save(path,dict(previous=chain[-1],cells=group),args.verify)
            chain.append(sha(path))
            decisions[head] = group
        for name,t in streams.items():
            t.reveal(i,decisions["policy"][name],decisions["f25"][name])
        print("Submitted reciprocal batch",i,flush=True)
    cells = {name:t.store(cache,name,args.verify) for name,t in streams.items()}
    check(design(gpu)==config, "Changed design")
    path = root/"submitted.json"
    save(path,dict(pilot=args.pilot,chain=chain,cells=cells),args.verify)
    if args.verify:
        save(path.with_suffix(".verified.json"),dict(record=sha(path)),False)
    print("Verified reciprocal outputs",len(cells),flush=True)


if __name__=="__main__":
    collect(prior.prior.ep.options())
