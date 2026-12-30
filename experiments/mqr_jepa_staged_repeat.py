"""Repeat the staged PushT controller using two archived source lists and matched policies."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import gc
from multiprocessing import get_context
from pathlib import Path
import sys
from typing import Iterator

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_patch_replan as old
from experiments import mqr_jepa_staged_control as stage

base, fit, clips, sha, e1, panel = stage.base, stage.fit, stage.clips, stage.sha, stage.e1, old.panel
OUT, CACHE = stage.OUT/"repeat", stage.CACHE/"repeat"
PRIOR = "63b3598b65acaa0a8a87f9f1d18ce3ad786e7aae0af2df5512731a113fce5ad2"
PRIMARY, LATE, FIRST, NO_RING = stage.PRIMARY, "frozen_late", "adjoint_ring", "adjoint_frozen_late"
ARMS = {k:(name,late) for k,(name,late) in stage.METHODS.items() if late or name in ("frozen",FIRST)}
WORLD = ("frozen", LATE, PRIMARY, NO_RING)
CONTRASTS = ("frozen", LATE, FIRST, NO_RING)


def design() -> dict:
    source = old.bind(PRIOR)
    initial = stage.design(base.observer.frames.groups(),panel.environment()["gpu"])
    files = (Path(__file__),ROOT/"experiments/mqr_jepa_staged_world.py",ROOT/"analysis/mqr_jepa_staged_repeat.py",
             ROOT/"analysis/mqr_jepa_staged_repeat_protocol.md",ROOT/"analysis/mqr_jepa_staged_results.md",
             ROOT/"analysis/mqr_jepa_contact_repeat.py",ROOT/"test_mqr_jepa_staged_repeat.py",
             ROOT/"test_mqr_jepa_staged_world.py",ROOT/"test_mqr_jepa_staged_repeat_audit.py",
             stage.OUT/"receipts.json", stage.OUT/"outcomes.json", old.OUT/"receipts.json",old.OUT/"outcomes.json")
    check(len(ARMS) == 13 and set(WORLD) <= set(ARMS) and len(stage.PREFIXES) == 11,"Different policies")
    return dict(primary=PRIMARY,world=list(WORLD),comparisons=list(CONTRASTS),prior=PRIOR,
                sources=old.PARENTS,precision=initial["precision"],first=initial["first"],
                methods={k:list(v) for k,v in ARMS.items()},
                code={**source["code"],**initial["code"],**{str(f.relative_to(ROOT)):sha(f) for f in files}})


def bind(selection: str) -> None:
    lock = panel.selection(OUT,selection)
    check(lock["design"] == design() and lock["code"] == panel.sources()
          and lock["runtime"] == panel.environment(),"Changed protocol, environment or input")


@dataclass(frozen=True)
class Batch:
    model: torch.nn.Module
    controllers: tuple
    processor: object
    spec: dict
    original: dict
    weight: int
    draw: int

    @property
    def key(self) -> str:
        return old.name(self.weight,self.draw)

    @property
    def group(self) -> str:
        return self.spec["group"]

    @property
    def record(self) -> Path:
        return (CACHE if self.group=="pilot" else OUT)/self.group/(self.key+".json")

    @property
    def folder(self) -> Path:
        return CACHE/self.group/self.key

    @property
    def fact(self) -> dict:
        return self.spec["inputs"][str(self.draw)]


def batches(selection: str, pilot: bool, world: bool = False) -> Iterator[Batch]:
    """Load a fresh set of frozen weights for each panel and training seed."""
    import cv2

    cv2.setNumThreads(1)
    gpu = e1.bind_gpu()
    if pilot:
        check(not selection,"Do not mix pilot and evaluation inputs")
    else:
        bind(selection)
    inventory,_,_ = stage.previous.forecast.training()
    _,processor = fit.tokens.preprocess()
    n = 0
    for group in (("pilot",) if pilot else ("published",) if world else old.PARENTS):
        spec,book = old.development() if pilot else old.audited(group)
        for w in spec["weights"]:
            info = inventory["weights"][str(w)]
            check(info["weights"] == spec["checkpoints"][str(w)],"Changed upstream weights")
            model = fit.checkpoint(w,info)
            policies = stage.controllers(w,gpu)
            before = stage.fingerprints(model,policies)
            for draw in spec["draws"]:
                yield Batch(model,policies,processor,spec,book[old.name(w,draw)],w,draw)
                n += 1
            check(stage.fingerprints(model,policies) == before, "Frozen policy changed")
            del model,policies
            gc.collect()
            torch.cuda.empty_cache()
    if not pilot:
        bind(selection)
    check(n == (1 if pilot else 9 if world else 81), "Incomplete panel")


def branch_names(prefix: str) -> dict[str,bool]:
    check(prefix in stage.PREFIXES, "Unexpected first policy")
    return {k:late for k,(first,late) in ARMS.items() if first == prefix}


def matching(case: dict, b: Batch, origins: dict) -> None:
    """Compare with existing results only after real execution has returned."""
    check(set(case["arms"]) == set(ARMS) and set(case["prefixes"]) == set(stage.PREFIXES)
          and case["draw"] == b.draw and case["weight"] == b.weight and case["origins"] == b.fact["starts"]
          and digest(np.asarray(case["scale"])) == b.fact["action_statistics_sha256"]
          and case["limit"] == float(np.sqrt(np.square(case["scale"][1]).mean())), "Unmatched record")
    if b.group == "pilot":
        # Reproduce all 13 branches of the archived development batch.
        key = f"dev-pusht-{b.key}"
        file = stage.OUT/"cells"/(key+".json")
        check(sha(file) == read(stage.OUT/"receipts.json")["cells"][key], "Changed pilot")
        prior = read(file)
        check(all(prior["arms"][k] == v for k,v in case["arms"].items()), "Pilot differs from development")
        return
    file = old.OUT/b.group/(b.key+".json")
    check(sha(file) == origins[b.group][b.key],"Changed reference")
    previous = read(file)
    check(all(case["arms"][k] == previous["arms"][v] for k,v in (("frozen","frozen"),(LATE,old.PRIMARY))),
          "Different Direct or second-only control")


def cell(b: Batch, archive, pool, verify: bool) -> dict:
    scale = old.scaler(b.fact,b.original)
    stats = np.stack([scale.mean_,scale.scale_])
    limit = float(np.sqrt(np.square(stats[1]).mean()))
    x,goal,private,past = base.physical.camera.inputs(archive,b.fact["starts"])
    check(digest(past) == b.fact["initial_history_sha256"],"Different initial history")
    models,policies,readers = b.controllers
    record = dict(weight=b.weight,draw=b.draw,origins=b.fact["starts"],scale=stats.tolist(),limit=limit,
                  prefixes={},arms={})

    def retain(name: str, data: dict) -> dict:
        return fit.retain(b.folder/(name+".npz"),data,verify)

    for name in stage.PREFIXES:
        solver = stage.previous.Solver(b.model,models,name,b.processor,scale)
        call,commands = solver(x,goal,past)
        check(len(solver.logs) == 1,"Extra first-stage plan")
        stage.previous.check_step(solver.logs[0],commands,stage.previous.setting(name,0)[1])
        initial = {"first_"+k:v for k,v in solver.logs[0].items()}
        first = retain("first_"+name,dict(initial,first=commands))
        issued = inverse_transform(commands,stats)
        state,slots,prefix = base.active(private,b.draw,issued,pool)
        after,calls = dict(prefix=prefix,slots=slots),[dict(call,issued=call["preceding"])]
        if len(slots):
            live = np.stack([state[i][3] for i in slots])
            history = issued[slots,-5:].copy()
            obs,current = base.scene.observe(b.model,b.processor,scale,live,goal[slots],history,
                                             readers.readers,stage.STAGES)
            nominal = inverse_transform(obs["commands"],stats)
            after.update(obs)
            calls.append(current)
        record["prefixes"][name] = dict(first=first,calls=calls,after=retain("after_"+name,after))
        for arm,enabled in branch_names(name).items():
            second = (stage.revised(policies[name],after,history,nominal,limit,enabled,fit.DEVICE)
                      if len(slots) else issued[:0])
            values = base.observer.continue_from(private,b.draw,issued,second,state,slots,pool)
            if arm == "frozen":
                old.check_direct(b.group,b.weight,b.draw,b.original,calls,dict(commands=commands),after,values)
            record["arms"][arm] = retain(arm,values)
    return record


@torch.no_grad()
def main(selection: str, workers: int, pilot: bool, verify: bool) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    check(1 <= workers <= 8 and not (pilot and verify),"Invalid workers or pilot")
    origins = {} if pilot else read(old.OUT/"receipts.json")["cells"]
    cells = {}
    with h5py.File(clips.SOURCE,"r") as archive,sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        for b in batches(selection,pilot):
            data = cell(b,archive,pool,verify)
            matching(data,b,origins)
            clips.save(b.record,data,verify)
            cells.setdefault(b.group,{})[b.key] = sha(b.record)
            print("Checked repeated staged controls",b.group,b.key,flush=True)
            del b
    if not pilot:
        clips.save(OUT/"receipts.json",dict(selection=selection,cells=cells),verify)
    print("Verified repeated staged controls",sum(map(len,cells.values())),len(ARMS),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--selection",default="")
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--freeze",action="store_true")
    action.add_argument("--pilot",action="store_true")
    action.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    if args.freeze:
        panel.make_lock(OUT,design(),"One terminal predictor gradient followed by actual pusher calibration.")
        print(sha(OUT/"design.json"))
    else:
        main(args.selection,args.workers,args.pilot,args.verify)
