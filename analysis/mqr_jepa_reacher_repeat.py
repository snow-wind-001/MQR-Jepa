"""Reconstruct the native CEM and substep motor responses for the extra Reacher groups."""
from __future__ import annotations

from math import comb
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_lewm_reacher as referee
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_reacher_repeat as run

native = run.native
PAIRS = tuple(("ring", name) for name in native.NAMES if name != "ring") + (("end", "recent"),)


def validate_layout(design: dict) -> None:
    """Check physical episode identity, chronological position and simulator grouping."""
    trial = design["pilot"]
    rows = np.array([g["selection"] for g in design["batches"]])
    check(rows.shape == ((1,3,3) if trial else (10,50,3)), "Wrong batch size")
    raw, episode, t = np.moveaxis(rows, 2, 0)
    check(np.all(raw == 201*episode+t) and np.all((0<=t)&(t<=175))
          and np.all(np.diff(raw,axis=1)>0) and len(np.unique(episode))==episode.size,
          "Repeated recording or missing target")
    pool = run.permitted()
    rng = np.random.default_rng(770963)
    perm = rng.permutation(len(pool))
    offsets = rng.integers(176, size=len(perm))
    selected = pool[perm]*201+offsets
    expected = np.sort(selected[500:503][None] if trial else selected[:500].reshape(10,50), axis=1)
    check(np.array_equal(expected, raw) and digest(pool)==design["eligible"]
          and all(v["seed"]==(772111 if trial else 770964+101*j)
                  for j,v in enumerate(design["batches"])), "Incorrect origin selection")


def paired(hit: np.ndarray, ticks: np.ndarray, motor: np.ndarray, sent: np.ndarray) -> dict:
    """Compare effects only over the part of the trajectory both controllers executed."""
    n = hit.shape[1]
    if (hit.shape != (len(native.NAMES),n) or not n or hit.shape != ticks.shape
            or motor.shape != (*hit.shape,100,2) or sent.shape != (*hit.shape,50,2)
            or (hit<0).any() or (hit>50).any() or not np.isfinite(motor).all()
            or not np.isfinite(sent).all() or (np.abs(motor)>1.).any()):
        raise ValueError("Incomplete or invalid physical record")
    duration = np.where(hit==0,50,hit)
    check(np.all(((2*duration==ticks) | ((hit>0)&(2*duration-1==ticks)))),
          "Unexecuted time in record")
    check(np.all(np.where(hit<=25, hit, 0)==np.where(hit[0]<=25,hit[0],0)), "First stage differs")
    stats, contrasts = {}, {}
    for i,name in enumerate(native.NAMES):
        active = np.arange(50)<duration[i,:,None]
        count = ((np.abs(sent[i])>1.).any(-1)&active).sum()
        stats[name] = dict(first=hit[i].tolist(), steps=int(duration[i].sum()),
                           outside=int(count), ticks=int(ticks[i].sum()))
    for left,right in PAIRS:
        a,b = native.NAMES.index(left),native.NAMES.index(right)
        change = (hit[a]>0).astype(int)-(hit[b]>0).astype(int)
        common = np.arange(50)<np.minimum(duration[a],duration[b])[:,None]
        actual = np.arange(100)<np.minimum(ticks[a],ticks[b])[:,None]
        requested = ((sent[a]!=sent[b]).any(-1)&common).any(1)
        moved = ((motor[a]!=motor[b]).any(-1)&actual).any(1)
        check(np.all(moved<=requested) and np.all((change==0)|moved), "Outcome with identical input")
        contrasts[left+"-"+right] = dict(changes=change.tolist(), force=int(moved.sum()),
                                         requests=int(requested.sum()))
    check(np.array_equal(hit[0],hit[native.NAMES.index("cleared")]), "Clear failed")
    return dict(arms=stats,pairs=contrasts)


def summarize(cells: list[dict], pilot: int) -> dict:
    """Paired exact tests, block sensitivity and simultaneous Holm adjustment."""
    n = 3 if pilot else 500
    draws = np.random.default_rng(241727).integers(n,size=(10000,n))
    arms, pairs = {}, {}
    for name in native.NAMES:
        records = [c["arms"][name] for c in cells]
        first = np.array([r["first"] for r in records])
        check(first.size == n, "Wrong denominator")
        row = {k:sum(r[k] for r in records) for k in ("steps","outside","ticks")}
        arms[name] = dict(success=int((first>0).sum()),early=int(((first>0)&(first<=25)).sum()),
                          batches=(first>0).sum(1).tolist(), **row)
    for a,b in PAIRS:
        key = a+"-"+b
        entries = [c["pairs"][key] for c in cells]
        d = np.array([r["changes"] for r in entries], dtype=int)
        rescued,lost = int((d>0).sum()), int((d<0).sum())
        active = rescued+lost
        p = min(1., 2*sum(comb(active,j) for j in range(min(rescued,lost)+1))/(1<<active))
        batches = d.sum(1).tolist()
        check(p==referee.public.exact(d.ravel().tolist()) and
              rescued-lost==arms[a]["success"]-arms[b]["success"], "Paired total mismatch")
        interval = np.quantile(d.ravel()[draws].mean(1), [.025,.975]).tolist()
        pairs[key] = dict(net=rescued-lost, saved=rescued, lost=lost, p=p,
                          interval=interval, batches=batches, cluster_p=referee.public.exact(batches),
                          force=sum(r["force"] for r in entries),requests=sum(r["requests"] for r in entries))
    primary = "ring-original"
    Holm = referee.holm({k:v["p"] for k,v in pairs.items()})
    sub = referee.holm({k:v["p"] for k,v in pairs.items() if k!=primary})
    for k in pairs:
        pairs[k].update(all_holm=Holm[k], mechanism_holm=sub.get(k))
    t = pairs[primary]
    replicated = (not pilot and t["p"]<.05 and min(sum(t["batches"][:5]),sum(t["batches"][5:]))>0)
    return dict(arms=arms,pairs=pairs,replicated=replicated)


def inspect(j, group, folder, cache, stamp, parent, upstream, cfg, dataset, scale, net, env) -> dict:
    local, spec = run.local(cfg,group)
    record, plans = [signed(folder/(k+".json")) for k in ("submitted","plans")]
    check(sha(folder/"submitted.json")==stamp and record["design"]==plans["design"]==parent
          and record["group"]==plans["group"]==j and record["plans"]==sha(folder/"plans.json")
          and plans["config"]==spec["config"],"Changed batch or protocol")
    raw = run.archive.retrieve(cache/"world.npz",plans["world"])
    a = run.archive.retrieve(cache/"control.npz",plans["control"])
    trace = run.archive.retrieve(cache/"execution.npz",record["execution"])
    slots = np.flatnonzero(raw["alive"][25]) if len(raw["alive"])>25 else np.empty(0,int)
    x = referee.observe(raw,slots,scale)
    check(np.array_equal(a["slots"],slots) and plans["inputs"]=={k:digest(v) for k,v in x.items()},
          "Incorrect observer input")
    peak = referee.rebuild(x,a)
    power = torch.ones(25,device="cuda:0",dtype=torch.float64)
    calls = referee.public.stages(raw,scale,"original",power,local.seed)
    tested = referee.public.official(raw,local,upstream,"original",power,net,calls)
    with native.native.renderer() as gl:
        played = native.base.replay_world(upstream,local,dataset,spec,referee.public.PhysicalReplay(raw))
    check(all(np.array_equal(raw[k],v) for k,v in played.items()) and gl==plans["gl"],
          "Replayed camera or input mismatch")
    k = native.NAMES.index("ring")
    with native.native.renderer() as other:
        main = native.base.replay_world(upstream,local,dataset,spec,referee.SharedPlans(raw,slots,a["queues"][k]))
    first = np.where(main["success"],main["hit"].argmax(0)+1,0)
    check(np.array_equal(first,trace["hit"][k]) and other["gl"]==gl["gl"],"Different world hits")
    with h5py.File(native.DATA,"r",swmr=True) as f:
        idx = np.asarray(group["selection"])[:,0]
        check(np.array_equal(f["pixels"][idx],raw["pixels"]) and
              np.array_equal(f["pixels"][idx+25],raw["goal"]),"Wrong camera pairs")
        steps,motor,sent = referee.replay(f,env,spec,raw,a,trace)
    result = paired(trace["hit"],steps,motor,sent)
    return dict(parent=stamp,group=j,solver=tested,active=len(slots),peak=peak,motor=digest(motor),
                fallback=int((~a["valid"]).sum()) if len(slots) else 0,**result)


@torch.inference_mode()
def main() -> None:
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
    args = run.options()
    root, cache = run.paths(args.pilot)
    upstream, cfg, dataset, scale, design = run.setup(args.pilot)
    source = signed(root/"submitted.json")
    check(read(root/"design.json")==design and sha(root/"design.json")==source["design"],
          "Unverified configuration")
    validate_layout(design)
    net = upstream.swm.wm.utils.load_pretrained(cfg.policy).eval().requires_grad_(False).cuda()
    net.interpolate_pos_encoding = True
    cells, hashes = [], []
    env = ReacherDMControlWrapper(task="qpos_match",seed=0)
    try:
        env.reset(seed=0)
        referee.actuators(env)
        for j,(group,stamp) in enumerate(zip(design["batches"],source["cells"],strict=True)):
            folder = root/str(j)
            file = folder/"audit.json"
            ready = file.with_suffix(".verified.json") if args.verify else file
            if not (args.resume and ready.exists()):
                cell = inspect(j,group,folder,cache/str(j),stamp,source["design"],upstream,cfg,
                               dataset,scale,net,env)
                run.seal(file,cell,args.verify)
            r = signed(file) if args.verify else read(file)
            check(r["parent"]==stamp and r["group"]==j,"Stale diagnostic")
            cells.append(r)
            hashes.append(sha(file))
            print("Rebuilt Reacher extension",j,flush=True)
    finally:
        env.close()
    final = summarize(cells,args.pilot)
    run.seal(root/"audit.json",dict(submitted=sha(root/"submitted.json"),cells=hashes,
             fallback=sum(x["fallback"] for x in cells),**final),args.verify)


if __name__ == "__main__":
    main()
