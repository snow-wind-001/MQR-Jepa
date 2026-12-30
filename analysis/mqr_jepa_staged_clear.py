"""Check staged CLEAR delivery with an independent stop rule and five-step derivatives."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_staged_repeat as prior
from analysis.mqr_jepa_intact_audit import TRAIN,check,read
from experiments import mqr_jepa_staged_clear as run

sha, old = run.sha, run.old
stats = prior.matched.paired


def first_hit(states: np.ndarray, target: np.ndarray, level: str) -> int | None:
    """Use one unbroken sequence so a strict hold can start before a replan."""
    hits,hold = run.clear.stopping.physical_hits("pusht",level,states[:,:5],target[:5])
    return run.clear.stopping.first_hit(hits,hold)


def play(item: tuple, *, level: str) -> tuple:
    """Use raw PushT without the CLEAR wrapper and recompute every stopping event from its states."""
    from stable_worldmodel.envs.pusht.env import PushT

    initial,target,seed,sent,success = item
    check(1<=len(sent)<=50 and (success or len(sent)==50),"Post-stop data")
    env = PushT()
    try:
        def snapshot():
            a,b = env.agent,env.block
            return [*a.position,*a.velocity,*b.position,b.angle,*b.velocity,b.angular_velocity]
        env.reset(seed=int(seed))
        path = [snapshot()]
        env._set_state(initial)
        env._set_goal_state(target)
        path.append(snapshot())
        states = []
        rgb = None
        for i,u in enumerate(sent,1):
            obs,_,_,truncated,_ = env.step(u.copy())
            check(not truncated,"Unexpected timeout")
            states.append(obs["state"])
            if i<=25:
                path.append(snapshot())
            if i==25 and len(sent)>25:
                rgb = env.render().copy()
        stop = first_hit(np.stack(states),target,level)
        check(stop==(len(sent) if success else None),"Wrong first successful hold")
        path.extend([path[-1]]*(27-len(path)))
        residual = prior.spatial.replay.status(states[-1],target)[1]
        return np.asarray(path,dtype="<f8"),np.array(snapshot()),residual,rgb
    finally:
        env.close()


class Replay:
    def __init__(self, pool, level: str):
        self.pool,self.level = pool,level

    def map(self, fn, tasks, chunksize: int):
        check(fn is prior.spatial.replay.play, "Unexpected replay")
        return self.pool.map(partial(play,level=self.level),tasks,chunksize=chunksize)


def independent(rows: list, spec: dict) -> dict:
    """Keep the pre-existing flags for earlier E1 or development sources."""
    marked = {(int(d),i) for d,k in spec["inputs"].items() for i in k["outside"]}
    groups = [[r for r in rows if r["weight"]==w and (r["draw"],r["slot"]) in marked] for w in TRAIN]
    ids = [[(r["source"],r["start"]) for r in arm] for arm in groups]
    check(len(marked)>0 and all(items==ids[0] and len(items)==len(marked) for items in ids),
          "Unmatched sensitivity samples")
    sources = np.asarray([e for e,_ in ids[0]])
    wins = {k:np.asarray([[r["arms"][k]["success"] for r in group] for group in groups])
            for k in old.ARMS}
    return dict(n=3*len(marked),distinct=len(set(sources)),counts={k:int(y.sum()) for k,y in wins.items()},
                differences={k:stats.clustered(wins[old.PRIMARY]-wins[k],sources) for k in old.CONTRASTS})


def results(rows: dict, specs: dict) -> dict:
    check(set(rows)==set(specs)==set(run.LEVELS),"Missing stopping rule")
    full = {k:prior.score(v,specs[k]) for k,v in rows.items()}
    p = {level+"_"+k:report["primary_minus"][k]["signs"]["p"]
         for level,report in full.items() for k in old.CONTRASTS}
    check(len(p)==8,"Incomplete comparison family")
    return dict(full=full,holm=stats.holm(p),
                outside={k:independent(v,specs[k]) for k,v in rows.items()})


@torch.no_grad()
def audit(selection: str, workers: int, pilot: bool, verify: bool) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    check(1<=workers<=8 and not (pilot and (verify or selection)),"Unrecognized audit")
    root = run.CACHE/"pilot" if pilot else run.OUT
    books,logs = {},{}
    for k in ("native","world"):
        path = root/(k+".json")
        books[k] = read(path)
        logs[k] = sha(path)
        check(books[k]["selection"]==selection and
              (pilot or read(root/(k+".verified.json"))=={"record":logs[k]}),"Incomplete submission")
    coeff = run.base.motion.inputs()["coefficients"]
    rows,checks,specs = {},{},{}
    with h5py.File(run.clips.SOURCE,"r",swmr=True) as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        for b in run.batches(selection,pilot):
            b.original["level"] = b.level
            key = b.level+"/"+b.key
            check(books["native"]["files"][key]==sha(b.record) and key not in checks,"Missing cell")
            case = read(b.record)
            check(case["origins"]==b.fact["starts"] and case["scale"]==b.original["scale"]
                  and set(case["arms"])==set(old.ARMS) and set(case["prefixes"])==set(old.stage.PREFIXES)
                  and case["limit"]==float(np.sqrt(np.square(case["scale"][1]).mean()))
                  and (case["weight"],case["draw"])==(b.weight,b.draw),"Changed native setting")
            for arm in old.WORLD:
                path = b.upstream(arm)
                check(books["world"]["files"][key+"/"+arm]==sha(path),"Changed World run")
                run.compare_world(b,arm,read(path),case)
            with patch.object(old.old,"check_direct",run.check_direct):
                data,checks[key] = prior.cell(b,run.selected(archive,b.fact["starts"]),Replay(pool,b.level),case,coeff)
            rows.setdefault(b.level,[]).extend(data)
            specs[b.level] = b.spec
            print("Rebuilt staged CLEAR",key,flush=True)
            del b
    check(set(checks)==set(books["native"]["files"]) and
          len(books["world"]["files"])==4*len(checks) and
          all(sha(root/(k+".json"))==v for k,v in logs.items()),"Incomplete replay")
    if not pilot:
        path = root/"outcomes.json"
        run.clips.save(path,dict(selection=selection,sources=logs,records=rows,
                                  checks=checks,**results(rows,specs)),verify)
        if verify:
            run.clips.save(root/"outcomes.verified.json",dict(record=sha(path)),False)
    print("Verified staged CLEAR independently",len(checks),len(old.ARMS),flush=True)


if __name__=="__main__":
    args = run.options(analysis=True)
    audit(args.selection,args.workers,args.pilot,args.verify)
