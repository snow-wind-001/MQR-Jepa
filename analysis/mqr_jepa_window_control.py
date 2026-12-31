"""Verify actual control, upstream CEM agreement and paired effects of residual observers."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_erasure_control as physics
from analysis import mqr_jepa_erasure_effects as statistics
from analysis import mqr_jepa_window_cache as teacher
from analysis import mqr_jepa_window_residual as replicate
from analysis.mqr_jepa_intact_audit import check,digest,read
from analysis.mqr_jepa_temporal_counts import sha,signed
from experiments import mqr_jepa_window_control as run


def validate_code(obs, nets, weights, name: str, past, reference: np.ndarray) -> float:
    """Verify inferred observation without ever using goal states to recompute it."""
    if name in ("base","window_native","frozen_roll"):
        baseline = "frozen_roll" if name=="frozen_roll" else "window_roll"
        y = physics.independent_sensor(obs,past,baseline)
    elif name.startswith("mix_"):
        key = name[4:]
        base = physics.independent_sensor(obs,past,"window_roll")
        low = physics.independent_sensor(obs,past,key)
        y = base+np.float32(weights[key])*(low-base)
    else:
        anchors = past.images[:,:2].contiguous()
        controls = past.blocks.flatten(2)
        tr = run.dev.wm.Trajectory(anchors,controls,teacher.explicit(obs.window,anchors,controls))
        net = nets[name] if name in nets else nets["ring"]
        y = replicate.rebuild(net,tr,"full" if name in nets else name)[:,-1].cpu().numpy()
    check(reference.shape==y.shape and np.allclose(y,reference,atol=1.e-5,rtol=2.e-5),
          "Different observation estimate")
    return float(np.max(np.abs(reference-y)))


def request(obs, name: str, seed: int, stage: int, row: int, slot: int, x: dict) -> dict:
    """Check the requested costs using a fresh call to the upstream solver."""
    proxy = "window_roll" if name=="window_native" else "frozen_roll"
    return physics.upstream(obs,proxy,seed,slot,stage,row,x)


def inspect(cfg: dict, seed: int, verify: bool) -> None:
    root,cache = run.paths(cfg["pilot"])
    spec,hidden,view,obs,nets,weights,pre = run.context(cfg,seed)
    plans,files,records,effects,audits = {},{},{},{},{}
    scale,n = np.array(spec["scale"]),cfg["n"]
    for name in run.NAMES:
        key = f"s{seed}-{name}"
        path = root/"plans"/(key+".json")
        check(run.ctl.complete(root,cache,name,seed,True), "Missing second-pass requests")
        plans[name] = run.archive.retrieve(cache/(key+".npz"),signed(path)["arrays"])
        files[name] = sha(path)
    with h5py.File(run.ctl.data.DB,"r",swmr=True) as f,run.ctl.native.simulator("tworoom") as env:
        for j,name in enumerate(run.NAMES):
            x = plans[name]
            feature = "base" if name=="window_native" else name
            check(np.array_equal(pre[feature][:n],x["first_current"])
                  and np.array_equal(view.goal[:n].cpu().numpy(),x["goal"]), "Changed initial request")
            gaps = [validate_code(obs,nets,weights,name,view.past,pre[feature])]
            applied = physics.verify_standardized(x["first_mean"],x["first_request"],scale)
            physics.verify_standardized(x["second_mean"],x["second_request"],scale)
            records[name],active,_ = physics.replay(env,f,spec["origins"][:n],x,False,hidden)
            check(np.array_equal(applied[active],x["applied"]), "Incorrect observation history")
            i = (j*29+seed*23)%n
            upstream = [request(obs,name,seed,0,i,i,x)]
            if len(active):
                blank = obs.empty.repeat(len(active),5,1)
                check(np.array_equal(blank.cpu().numpy(),x["observed"]), "Hidden state leakage")
                sub = torch.as_tensor(active,device=blank.device)
                h = run.mem.Prefix(torch.cat((view.past.images[sub],blank),1),
                    torch.cat((view.past.blocks[sub],torch.from_numpy(applied[active]).to(blank.device)),1))
                gaps.append(validate_code(obs,nets,weights,name,h,x["second_current"]))
                check(np.array_equal(x["second_current"],
                      run.estimate(name,obs,nets,weights,h).cpu().numpy()), "Changed replan")
                k = (j*31+seed*7)%len(active)
                upstream.append(request(obs,name,seed,1,k,active[k],x))
            else:
                check(not x["observed"].size and not x["second_current"].size, "Fake replanning")
            audits[name] = dict(upstream=upstream,peak=max(gaps))
            effects[name] = [physics.compare(x,plans["ring"],a,b)
                for a,b in zip(records[name],records["ring"],strict=True)]
            print("Replayed residual controller",seed,name,flush=True)
    run.seal(root/f"audit-{seed}.json",dict(design=sha(root/"design.json"),seed=seed,plans=files,
         sources=spec["origins"][:n],rows=records,effects=effects,checks=audits),verify)


def qualify(n: int, contrasts: dict) -> bool:
    """A shared-development result cannot by itself claim independent confirmation."""
    return n==200 and all(len(contrasts[k]["weights"])==3 and min(contrasts[k]["weights"])>0
                          and contrasts[k]["holm"]<.05 for k in run.PRIMARY)


def aggregate(cfg: dict, verify: bool) -> None:
    root, cache = run.paths(cfg["pilot"])
    weights, n = cfg["weights"],cfg["n"]
    files = [root/f"audit-{s}.json" for s in weights]
    records = [signed(k) for k in files]
    origins = records[0]["sources"]
    check(len(set(i for i,t in origins))==n and len(origins)==n and all(
          row["seed"]==seed and row["sources"]==origins and row["design"]==sha(root/"design.json")
          and set(row["rows"])==set(run.NAMES) for seed,row in zip(weights,records,strict=True)),
          "Wrong video grouping")
    if not cfg["pilot"]:
        check(digest(np.asarray(origins,np.int64))==cfg["partition"]["cases"]["dev"], "Source switch")
    hits, altered, results = {},{},{}
    for name in run.NAMES:
        for seed,r in zip(weights,records,strict=True):
            check(r["plans"][name]==sha(root/f"plans/s{seed}-{name}.json")
                  and run.ctl.complete(root,cache,name,seed,True) and
                  [p["slot"] for p in r["rows"][name]]==list(range(n)), "Incomplete checkpoint")
        h = np.array([[p["success"] for p in r["rows"][name]] for r in records],np.int64)
        t = np.array([[p["stop"] for p in r["rows"][name]] for r in records])
        check(np.isin(h,(0,1)).all() and ((t>0)&(t<=50)&((t==50)|(h>0))).all(), "Bad stop")
        hits[name] = h
        altered[name] = np.array([[p["first"]>0 for p in r["effects"][name]] for r in records])
        results[name] = dict(success=h.sum(1).tolist(),early=((t<=25)&(h>0)).sum(1).tolist(),
                            steps=t.sum(1).tolist(),calls=(n+(t>25).sum(1)).tolist())
    contrast = statistics.score(hits,altered,run.PRIMARY,run.MECHANISM)
    run.seal(root/"effects.json",dict(design=sha(root/"design.json"),results=results,contrasts=contrast,
        qualified=qualify(n,contrast),receipts=[sha(f) for f in files],sources=origins),verify)
    print("Checked predeclared contrasts",len(weights),n,flush=True)


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=range(3))
    p.add_argument("--pilot",type=int,default=0)
    p.add_argument("--verify",action="store_true")
    a = p.parse_args()
    cfg = run.design(a.pilot,run.ctl.data.setup())
    check(read(run.paths(a.pilot)[0]/"design.json")==cfg,"Changed evaluation")
    if a.seed is None:
        aggregate(cfg,a.verify)
    else:
        check(a.seed in cfg["weights"],"Invalid trial seed")
        inspect(cfg,a.seed,a.verify)


if __name__=="__main__":
    main()
