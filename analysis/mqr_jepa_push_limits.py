"""Reconstruct clipped/unclipped PushT controls, actual hits and per-step state bounds."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_lewm_pusht as public
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_push_limits as run

base = run.base


def requests(x: dict, original: dict, scale, mode: str) -> np.ndarray:
    """Use FP32 in-place inverse scaling just like sklearn, then mask only real requests."""
    q = np.zeros_like(x["sent"])
    for start in range(0,len(q),25):
        state = original if not start else x
        u = state[str(start//25)+"_command"].copy().reshape(-1,25,2)
        u *= scale.scale_
        u += scale.mean_
        ids = np.flatnonzero(x["alive"][start])
        check(len(u)==len(ids), "Compaction mismatch")
        for j,i in enumerate(ids):
            end = min(25,len(q)-start)
            mask = x["alive"][start:start+end,i]
            q[start:start+end,i][mask] = u[j,:end][mask]
    target = np.maximum(-1.,np.minimum(1.,q)) if mode=="limited" else q
    check(np.array_equal(target,x["sent"]), "Optimized and executed controls disagree")
    return q


def violations(u: np.ndarray, state: np.ndarray) -> dict:
    if u.shape != (2,) or state.shape != (7,) or not (np.isfinite(u).all() and np.isfinite(state).all()):
        raise ValueError("Malformed state or request")
    flags = dict(command=bool(np.max(abs(u))>1.),
                 pusher=bool(np.max(np.abs(state[:2]-256.))>256.),
                 block=bool(np.max(np.abs(state[2:4]-256.))>256.),
                 angle=bool(not 0.<=state[4]<=2.*np.pi), velocity=bool(np.max(abs(state[5:]))>512.))
    flags["state"] = any(flags[k] for k in ("pusher","block","angle","velocity"))
    return flags


def physical(x: dict, details: dict) -> dict:
    from stable_worldmodel.envs.pusht.env import PushT
    ids = np.asarray(details["selection"])[:,0]
    with h5py.File(base.DATA,"r",swmr=True) as f:
        initial = f["state"][ids]
        goals = f["state"][ids+25]
    env = PushT()
    peak = np.zeros(4)
    issues, first = [], []
    bounds = {k:[] for k in violations(np.zeros(2),np.zeros(7))}
    try:
        for j,(state,target) in enumerate(zip(initial,goals,strict=True)):
            env.reset(seed=details["config"]["seed"]+j)
            env._set_state(state)
            env._set_goal_state(target)
            end = 0
            for t,u in enumerate(x["sent"][:,j]):
                check(x["alive"][t,j], "Missing intervention")
                obs,_,hit,timeout,_ = env.step(u.copy())
                s = obs["state"]
                v = violations(u,s)
                check(not timeout and hit==x["hit"][t,j] and v["state"]!=env.observation_space.contains(obs),
                      "Inconsistent native score or declared bounds")
                peak = np.maximum(peak,[np.max(abs(u)),np.max(np.abs(s[:2]-256.)),
                                         np.max(np.abs(s[2:4]-256.)),np.max(abs(s[-2:]))])
                keys = [k for k,bad in v.items() if bad]
                if keys:
                    issues.append([j,t+1,keys,u.tolist(),s.tolist()])
                    for key in keys:
                        bounds[key].append((j,t+1))
                if hit:
                    end = t+1
                    break
            check(bool(end) == bool(x["success"][j]) and int(x["alive"][:,j].sum())==(end or 50),
                  "Wrong end-of-episode mask")
            first.append(end)
    finally:
        env.close()
    counts = {k:dict(steps=len(v), rows=len(set(j for j,_ in v)), first=sum(t<=25 for j,t in v),
                    second=sum(t>25 for j,t in v)) for k,v in bounds.items()}
    return dict(first=first, success=sum(t>0 for t in first), early=sum(0<t<=25 for t in first),
                executed=int(x["alive"].sum()), peak=peak.tolist(), counts=counts, issues=issues)


def effect(a: dict, b: dict) -> dict:
    """Separate effects of request clipping from shifts in compacted replanning slots."""
    n = len(a["success"])
    active = [np.flatnonzero(v["alive"][25]) if len(v["alive"])>25 else np.array([],int) for v in (a,b)]
    ids,ja,jb = np.intersect1d(*active,return_indices=True)
    image = plan = np.empty(0, int)
    if len(ids):
        image = ids[(a["cameras"][4,ids]!=b["cameras"][4,ids]).any(axis=(1,2,3))]
        plan = ids[(a["1_command"][ja]!=b["1_command"][jb]).any(axis=(1,2))]
        check(not set(plan)-set(image)-set(ids[ja!=jb]), "Changed solver with same inputs and RNG")
    delta = b["success"].astype(int)-a["success"].astype(int)
    until = min(len(a["sent"]),len(b["sent"]))
    controls = (a["sent"][:until] != b["sent"][:until]).any(-1)
    mask = controls & a["alive"][:until] & b["alive"][:until]
    check(len(delta)==n and np.all((delta==0)|mask.any(0)), "Score change before changed command")
    return dict(replanned=[len(x) for x in active], common=ids.tolist(),
                activated=np.setdiff1d(active[1],active[0]).tolist(),
                removed=np.setdiff1d(active[0],active[1]).tolist(), changed=int(mask.any(0).sum()),
                shifted=ids[ja!=jb].tolist(), image=image.tolist(), plan=plan.tolist(),
                saved=np.flatnonzero(delta>0).tolist(),lost=np.flatnonzero(delta<0).tolist())


@torch.inference_mode()
def main() -> None:
    args = base.options()
    upstream,cfg,dataset,scale,power,details,spec,raw = run.inputs(args)
    folder,cache = run.paths(args)
    record = signed(folder/"submitted.json")
    check(spec==read(folder/"design.json") and record["design"]==sha(folder/"design.json")
          and set(record["records"])==set(raw), "Unregistered output")
    net = base.released.model()
    panels = {}
    for k,prior in raw.items():
        group, results = {}, {}
        for mode in run.MODES:
            x = run.archive.retrieve(cache/k/(mode+".npz"),record["records"][k][mode])
            if mode=="native":
                check(all(np.array_equal(v,x[key]) for key,v in prior.items() if not key.startswith("0_")),
                      "Disabled limit changed a native array")
            u = requests(x,prior,scale,mode)
            temp = {key:v for key,v in prior.items() if key.startswith("0_")}
            temp.update(x, sent=u)
            replay = base.replay_world(upstream,cfg,dataset,details,public.PhysicalReplay(x))
            check(all(np.array_equal(x[key],v) for key,v in replay.items()),"Changed physical trajectory")
            calls = public.stages(temp,scale,k,power,cfg.seed)
            trials = public.official(temp,cfg,upstream,k,power,net,calls[1:]) if mode=="limited" else 0
            summary = physical(x,details)
            violations = int((np.abs(u)>1.).any(-1).sum())
            if mode=="limited":
                check(not summary["counts"]["command"]["steps"], "Out-of-bounds bounded command")
            results[mode] = dict(**summary,before_clip=violations,checked_calls=trials)
            group[mode] = x
            print("Verified boundary replay",k,mode,flush=True)
        panels[k] = dict(**results,contrast=effect(group["native"],group["limited"]))
    run.seal(folder/"audit.json",dict(submitted=sha(folder/"submitted.json"),panels=panels),args.verify)


if __name__ == "__main__":
    main()
