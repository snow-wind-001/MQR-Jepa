"""Replay recorded UR5 windows with a shared full-sequence command response. No robot I/O."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_reciprocal as earlier
from mqr.jepa import transport as model

old, save, sha = earlier.old, earlier.save, earlier.sha
OUT, CACHE = earlier.OUT.parent/"transport", earlier.CACHE.parent/"transport"


def paths(pilot: int) -> tuple[Path, Path]:
    return (CACHE/f"pilot{pilot}",)*2 if pilot else (OUT, CACHE/"native")


def design(gpu: str) -> dict:
    parent = earlier.design(gpu)
    check(parent == read(earlier.OUT/"design.json"), "Changed earlier inputs")
    saved = [earlier.OUT/(k+".json") for k in ("submitted","scores")]
    for path in saved:
        check(read(path.with_suffix(".verified.json"))==dict(record=sha(path)), "Unverified predecessor")
    files = [Path(__file__), Path(model.__file__), Path(earlier.__file__), ROOT/"mqr/jepa/recording_memory.py",
             ROOT/"analysis/mqr_jepa_transport.py", ROOT/"analysis/mqr_jepa_reciprocal.py",
             ROOT/"analysis/mqr_jepa_transport_protocol.md", ROOT/"test_mqr_jepa_transport.py",
             earlier.OUT/"design.json", *saved]
    return dict(gpu=gpu, code={**parent["code"],**{str(p.relative_to(ROOT)):sha(p) for p in files}},
                views=list(old.prior.VIEWS), weights=list(TRAIN), modes=list(model.MODES), primary="ring",
                support=80, end=136, batch=4, context=397, actions=50, latent=192, ridge=1.,
                torch=str(torch.__version__), scope="offline replay only")


class Trial(earlier.Trial):
    """The previous physical inputs and commit format, with one shared set of learners."""

    def __init__(self, data: dict, start: int, stop: int):
        self.data = data
        rows, self.blocks = old.schedule(data["starts"][:,0],start,stop)
        self.learner = model.Transport(earlier.prefix(data,rows), old.tensor(data["raw"][rows,25:]),
                                       old.tensor(data["z"][rows,10]))
        check(self.learner.nx == 397 and self.learner.units.command.device == torch.device("cuda:0"),
              "Changed context or device")
        self.outputs = {"policy":{}, "f25":{}}
        self.support = len(rows)

    def plan(self, batch: int) -> dict:
        rows = self.blocks[batch]
        check(self.learner.rows==rows[0], "Noncausal adaptation")
        proposals = self.learner.plan(batch,earlier.prefix(self.data,rows),old.tensor(self.data["z"][rows,10]))
        return self.record("policy",batch,proposals)

    def predict(self, batch: int, plans: dict) -> dict:
        self.verify_record("policy",plans)
        actual = old.tensor(self.data["raw"][self.blocks[batch],25:])
        return self.record("f25",batch,self.learner.predict(batch,actual))

    def reveal(self, batch: int, plans: dict, predictions: dict) -> None:
        self.verify_record("policy",plans)
        self.verify_record("f25",predictions)
        self.learner.update(batch,old.tensor(self.data["z"][self.blocks[batch],10]))

    def store(self, cache: Path, label: str, verify: bool) -> dict:
        earlier.prior.prior.ep.continuity(self.data)
        check(self.learner.pending is None and self.learner.executed is None, "Partial batch")
        files = {}
        for task,outputs in self.outputs.items():
            arrays = {k:np.concatenate(v) for k,v in outputs.items()}
            files[task] = old.prior.fit.retain(cache/f"{label}-{task}.npz",arrays,verify)
        return dict(files=files, numerical_bytes=self.learner.nbytes,
                    support=self.support, rows=self.learner.rows)


@torch.inference_mode()
def collect(args) -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    gpu = old.e1.bind_gpu()
    torch.use_deterministic_algorithms(True)
    spec = design(gpu)
    files,_ = earlier.prior.prior.ep.previous.inventory(bool(args.pilot))
    root,cache = paths(args.pilot)
    save(root/"design.json",spec,args.verify)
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
        plans = {key:t.plan(i) for key,t in streams.items()}
        file = root/f"group-{i:02}-policy.json"
        save(file,dict(previous=chain[-1],cells=plans),args.verify)
        chain.append(sha(file))
        forecasts = {key:t.predict(i,plans[key]) for key,t in streams.items()}
        file = root/f"group-{i:02}-f25.json"
        save(file,dict(previous=chain[-1],cells=forecasts),args.verify)
        chain.append(sha(file))
        for name,t in streams.items():
            t.reveal(i,plans[name],forecasts[name])
        print("Submitted transport batch", i, flush=True)
    cells = {name:t.store(cache,name,args.verify) for name,t in streams.items()}
    check(design(gpu)==spec, "Changed design during fitting")
    path = root/"submitted.json"
    save(path,dict(pilot=args.pilot,chain=chain,cells=cells),args.verify)
    if args.verify:
        save(path.with_suffix(".verified.json"),dict(record=sha(path)),False)
    print("Verified transport outputs", len(cells), flush=True)


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.pilot<0:
        parser.error("Use a nonnegative pilot version")
    return args


if __name__=="__main__":
    collect(options())
