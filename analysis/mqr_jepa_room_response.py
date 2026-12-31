"""Rebuild motor gain, orthogonal keys, box projection, delivered motion and paired comparisons."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_marker_response as legacy
from analysis import mqr_jepa_secant_physics as physics
from analysis.mqr_jepa_second_panel import holm
from analysis.mqr_jepa_intact_audit import digest
from analysis.mqr_jepa_temporal_counts import check, read, sha, signed
from experiments import mqr_jepa_room_response as exp

NAMES = exp.NAMES
MAIN = NAMES.index("ring")


def scalar(points: np.ndarray, requests: np.ndarray) -> float:
    u = np.sum(np.clip(requests.astype(float),-1.,1.),axis=0)
    delta = points[-1,:2]-points[0,:2]
    if np.hypot(*delta) < np.sqrt(max(0.,points[0,2])/np.pi):
        return 0.
    valid = [q/c for q,c in zip(delta,u,strict=True) if abs(c)>1.e-8 and abs(c)>=max(abs(u))/4]
    g = max(valid,default=0.)
    return float(g if g>1.e-8 else 0.)


def check_calibration(src: tuple, value: float) -> None:
    samples = []
    for key in sorted(src[2]):
        x = exp.load_array(src,key)
        for j,i in enumerate(x["slots"]):
            points = np.stack((x["start_rgb"][i],x["goal_rgb"][i],x["measured"][j]))
            s = scalar(points,x["first"][i])
            if legacy.visible(points) and s>0:
                samples.append(s)
    check(len(samples)>0 and np.median(samples)==value,"Calibration disagrees with fit sources")


def project(u: np.ndarray, target: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Independent KKT solution by bisection, with explicit box boundary handling."""
    check(np.isfinite(w).all() and (w>0).all(), "Invalid allocation")
    x = np.clip(u.astype(float),-1.,1.)
    y = np.clip(target, -25.,25.)
    weight = w[:,:,None]
    lo = ((-1.-x)/weight).min(1)
    hi = ((1.-x)/weight).max(1)
    for _ in range(62):
        mid = (lo+hi)*.5
        sign = np.clip(x+mid[:,None]*weight,-1.,1.).sum(1)<y
        lo,hi = np.where(sign,mid,lo), np.where(sign,hi,mid)
    result = np.clip(x+((lo+hi)*.5)[:,None]*weight,-1.,1.)
    result = np.where((abs(y)==25.)[:,None], np.sign(y)[:,None], result)
    check(np.max(abs(result.sum(1)-y))<1.e-10, "Bisection mass error")
    return result.astype(u.dtype)


def reference(x: dict, mode: str) -> tuple[np.ndarray,np.ndarray]:
    n = len(x["first"])
    v = []
    for z,u in (("initial","nominal"),("query","proposal")):
        visual = np.diff(x[z][:,[0,2,3,4,5,6]].astype(float),axis=1)/np.sqrt(2*x[z].shape[-1])
        motor = x[u].astype(float).reshape(n,5,5,2).mean(2)/2.
        q = motor if mode=="command" else np.concatenate((visual,motor),axis=2)
        if mode=="endpoint":
            q = np.broadcast_to(q.sum(1,keepdims=True),q.shape)
        state = legacy.post_states(q,"instant" if mode=="endpoint" else mode)
        check(np.max(abs(np.linalg.norm(state,axis=2)-1.)) < 1.e-11, "Non-orthogonal readout")
        v.append(state)
    a,b = v
    w = np.exp(np.einsum("ij,ikj->ik",a[:,-1],b))
    a[:,:,-1] -= 1.
    b[:,:,-1] -= 1.
    numerator = np.einsum("ij,ikj->ik",a[:,-1],b)
    transfer = np.clip(numerator/(1+np.sum(a[:,-1]**2,axis=-1,keepdims=True)),0.,1.)
    return transfer,w


def validate(x: dict, scale: np.ndarray, fixed: float, saved: dict) -> dict:
    """Use a separate rotation, gain solver, Lagrange multiplier and clock calculation."""
    n = len(x["first"])
    check(saved["queue"].shape == (n,len(NAMES),25,2) and saved["queue"].dtype == np.float32
          and np.isfinite(saved["queue"]).all(), "Wrong alternatives")
    if n == 0:
        check(set(saved)=={"queue"}, "A stopped row re-entered")
        return dict(n=0, gap=0.)
    fields = ("enabled","scale","residual","transfer","weights","forecast","requested")
    check(set(saved)=={"queue",*fields}, "Unexpected outputs")
    y0,g,y = [x[k][:,:2] for k in ("start_rgb","goal_rgb","measured")]
    points = np.stack((x["start_rgb"],x["goal_rgb"],x["measured"]),1)
    visible = np.array([legacy.visible(t) for t in points])
    slopes = np.array([scalar(p,u) for p,u in zip(points,x["first"],strict=True)])
    first = np.clip(x["first"].astype(float),-1.,1.).sum(1)
    same = np.clip(x["queue"].astype(float),-1.,1.).cumsum(1)[:,4::5]
    commands = np.stack((x["first"],x["queue"]),1)
    overlap,profile = reference(x,"ring")
    gap = 0.
    for j,mode in enumerate(exp.net.MODES):
        gain = np.full(n,fixed) if mode.startswith("fixed_") else slopes.copy()
        ok = visible & (gain>0.)
        s = np.where(ok,gain,1.)[:,None]
        r = y-y0-s*first
        if mode in ("endpoint","instant","sum","command","lag","swap"):
            k,w = reference(x,mode)
        else:
            k,w = overlap.copy(),profile.copy()
        if mode not in ("endpoint","instant","sum","command","lag","swap","ring","late","even"):
            k.fill(0.)
        if mode.endswith("even") or mode=="straight":
            w.fill(1.)
        by_time = np.repeat(w,5,axis=1)
        if mode=="late":
            by_time = np.broadcast_to(np.arange(1.,26.),(n,25))
            w[:] = [3.,8.,13.,18.,23.]
        forecasts = y[:,None]+s[:,None]*same+np.einsum("it,ij->itj",k,r)
        target = (g-y-k[:,[-1]]*r)/s
        if mode == "brake":
            cmd = np.zeros_like(x["queue"])
        elif mode == "direct":
            ok.fill(False)
            cmd = x["queue"]
        elif mode == "old":
            cap = np.hypot(*scale[1])/np.sqrt(2.)
            decisions = [legacy.decision(t,a[-1],b,c*np.arange(1,26),cap,"ring")
                         for t,a,b,c in zip(points,x["history"],commands,by_time,strict=True)]
            cmd = np.stack([q[0] for q in decisions])
            ok = np.asarray([q[1] for q in decisions],bool)
            forecasts[:,[0,2,4]] = [q[-1] for q in decisions]
        else:
            basis = np.zeros_like(x["queue"]) if mode=="straight" else x["queue"]
            cmd = np.where(ok[:,None,None],project(basis,target,by_time),x["queue"])
        for name,a in zip(fields,(ok,gain,r,k,w,forecasts,target),strict=True):
            b = saved[name][:,j]
            check(a.shape==b.shape and a.dtype==b.dtype, "Incorrect diagnostic type "+name)
            err = np.abs(a.astype(float)-b.astype(float)).max()
            check(err<1.e-9, "Wrong "+mode+" "+name)
            gap = max(gap,float(err))
        check(np.array_equal(cmd,saved["queue"][:,j]),"Different requests "+mode)
    p = saved["queue"][:,MAIN]
    goal = np.clip(p[:,:20].astype(float),-1.,1.).sum(1)
    fast = np.sign(goal)*np.minimum(abs(goal),10.)
    slow = goal-fast
    a = np.stack((fast[:,0],slow[:,1]),1)/10
    b = np.stack((slow[:,0],fast[:,1]),1)/10
    for j,pattern in enumerate(((a,b),(b,a))):
        test = saved["queue"][:,j-2]
        check(np.array_equal(test[:,:20],np.repeat(np.stack(pattern,1),10,axis=1).astype(p.dtype))
              and np.array_equal(test[:,20:],p[:,20:]) and
              abs(np.clip(test[:,:20].astype(float),-1.,1.).sum(1)-goal).max()<1.e-5,
              "Order diagnostic changed motor budget")
    return dict(n=n,gap=gap)


def verify_physics(env, f, origins: list, x: dict, parent: dict, choice: dict, trace: dict) -> dict:
    """Restore each origin independently. Include t=50 successes, never continue past a hit."""
    ix = x["slots"]
    n = len(origins)
    names = len(NAMES)
    check(np.array_equal(ix,np.flatnonzero(parent["stop"]>25)), "Early success restarted")
    hit = np.repeat(parent["hit"][:,None],names,1)
    stop = np.repeat(parent["stop"][:,None],names,1)
    issued = np.zeros_like(hit)
    applied = np.zeros_like(hit)
    mass = np.zeros_like(stop,dtype=float)
    orders = np.zeros_like(hit)
    check(trace["mapping"].shape == (len(ix),names) and len(trace["hits"])==len(trace["stops"])
          ==len(trace["positions"]) and trace["hits"].dtype == bool, "Bad trace")
    index = 0
    for j,i in enumerate(ix):
        record = {}
        queues = choice["queue"][j]
        for k,tail in enumerate(queues):
            token = digest(tail)
            if token not in record:
                record[token] = index
                target = physics.restore(env,f,exp.TASK,int(i),origins[i])
                t = int(trace["stops"][index])
                check(25<t<=50 and (t==50 or trace["hits"][index]), "Incomplete suffix")
                for step,u in enumerate(np.concatenate((x["first"][i],tail))[:t],1):
                    end, details = physics.step(env,exp.TASK,target,u)
                    check(end==(step==t and bool(trace["hits"][index])) and
                          np.array_equal(details["position"],trace["positions"][index,step-1])
                          and np.array_equal(details["effective"],u.clip(-1.,1.)),
                          "Different native stop, trajectory or actuation")
                check(not trace["positions"][index,t:].any() and
                      np.array_equal(trace["positions"][index,:25],parent["positions"][i,:25]),
                      "Changed prefix or stale suffix")
                if k == 0:
                    check(np.array_equal(parent["positions"][i],trace["positions"][index]),
                          "Direct replay mismatch")
                index += 1
            r = record[token]
            check(trace["mapping"][j,k] == r, "Cross-row action lookup")
            hit[i,k],stop[i,k] = trace["hits"][r],trace["stops"][r]
        u = np.clip(queues,-1.,1.)
        sums = u.astype(float).sum(1)
        mass[i] = abs(sums-sums[MAIN]).max(1)
        check(abs(sums[-1]-sums[-2]).max()<1.e-10, "Effective total differs by order")
        for k in range(names):
            t = min(stop[i,k],stop[i,MAIN])-25
            issued[i,k] = np.any(queues[k,:t]!=queues[MAIN,:t])
            applied[i,k] = np.any(u[k,:t]!=u[MAIN,:t])
            orders[i,k] = stop[i,k]<stop[i,MAIN]
    check(index==len(trace["hits"]) and np.array_equal(hit[:,0],parent["hit"])
          and np.array_equal(stop[:,0],parent["stop"]), "Changed Direct or unscored row")
    forecast = {}
    for t in (5,15,25):
        use = np.flatnonzero(parent["stop"][ix]>=25+t)
        if len(use):
            k = t//5-1
            y = parent["tracks"][ix[use],k+5,:2]
            error = choice["forecast"][use,:,k]-y[:,None]
            keep = choice["enabled"][use,MAIN]&choice["enabled"][use,NAMES.index("old")]
            forecast[str(t)] = dict(at=ix[use[keep]].tolist(),error=(error[keep]**2).sum(-1).tolist())
    return dict(starts=origins, hits=hit.tolist(), stops=stop.tolist(), issued=issued.tolist(),
                applied=applied.tolist(), totals=mass.tolist(), earlier=orders.tolist(),
                predictions=forecast, replays=index, enabled=int(choice["enabled"][:,MAIN].sum()) if len(ix) else 0)

def inference(delta: np.ndarray, weights: np.ndarray, seed: int, draws: int) -> tuple:
    """One independent episode per row, same bootstrap indices for both releases."""
    check(delta.ndim==2 and set(np.unique(delta)) <= {-1,0,1}
          and len(weights)==len(delta), "Wrong signed changes")
    strata = [np.flatnonzero(weights==w) for w in exp.plans.TRAIN]
    check(len(set(map(len,strata)))==1 and sum(map(len,strata))==len(delta), "Unbalanced releases")
    rng = np.random.default_rng(seed)
    changes = np.zeros((draws,delta.shape[1]),np.int32)
    for idx in strata:
        for first in range(0,draws,100):
            view = changes[first:first+100]
            samples = rng.choice(idx,size=(len(view),len(idx)))
            view += delta[samples].sum(1,dtype=np.int32)
    intervals = np.quantile(changes/len(delta),[.025,.975],axis=0).T
    p = []
    for d in delta.T:
        n = np.count_nonzero(d)
        p.append(float(binomtest(int((d>0).sum()),int(n)).pvalue) if n else 1.)
    return p,intervals


def summarize(records: list, weights: np.ndarray, rule: dict) -> dict:
    starts = np.asarray([v for cell in records for v in cell["starts"]])
    check(len(starts)==len(weights)==len(np.unique(starts[:,0])), "Repeated source")
    y,t,issued,applied,mass = [np.concatenate([np.asarray(v[k]) for v in records])
                                for k in ("hits","stops","issued","applied","totals")]
    check(y.shape==t.shape==(len(starts),len(NAMES)) and np.all(y|(t==50)) and
          ((t>25)==(t[:,0:1]>25)).all(), "Unpaired first-stage outcomes")
    n = len(exp.net.MODES)
    delta = y[:,[MAIN]].astype(np.int8)-y[:,:n].astype(np.int8)
    p,ci = inference(delta,weights,rule["seed"],rule["draws"])
    arms = {name:dict(hits=int(y[:,j].sum()),last=int((y[:,j]&(t[:,j]==50)).sum()),
             steps=int(t[:,j].sum())) for j,name in enumerate(NAMES)}
    comparisons = {}
    for j,name in enumerate(exp.net.MODES):
        if j==MAIN:
            continue
        d = delta[:,j]
        comparisons[name] = dict(net=int(d.sum()),saved=int((d>0).sum()),lost=int((d<0).sum()),
            weights=[int(d[weights==w].sum()) for w in exp.plans.TRAIN],
            issued=int(issued[:,j].sum()),applied=int(applied[:,j].sum()),
            changed_totals=int((mass[:,j]>1.e-5).sum()),peak_total=float(mass[:,j].max()),
            rate=float(d.mean()),interval=ci[j].tolist(),p=p[j])
    x,z = y[:,-2:].T
    orders = dict(disagree=int(np.count_nonzero(x!=z)),x_only=int((x&~z).sum()),y_only=int((z&~x).sum()),
                  extra=int(((x|z)&~y[:,MAIN]).sum()),earlier_x=int((t[:,-2]<t[:,-1]).sum()),
                  earlier_y=int((t[:,-2]>t[:,-1]).sum()))
    predictions = {}
    for j in ("5","15","25"):
        rows = [u for cell in records if j in cell["predictions"] for u in cell["predictions"][j]["error"]]
        if rows:
            predictions[j] = dict(n=len(rows),mse=dict(zip(exp.net.MODES,np.mean(rows,axis=0).tolist(),strict=True)))
        else:
            predictions[j] = dict(n=0,mse={})
    return dict(origins=digest(starts),n=len(y),active=int((t[:,0]>25).sum()),arms=arms,
                enabled=sum(x["enabled"] for x in records),replays=sum(x["replays"] for x in records),
                comparisons=comparisons,order=orders,forecasts=predictions)


def panels(args) -> dict:
    inputs,panels = {},{}
    grid = None
    for version in exp.VERSIONS:
        cfg = argparse.Namespace(**{**vars(args),"version":version})
        src = exp.source(version,args.part)
        if grid is not None:
            check(grid==src[0]["grid"], "Releases do not share starts")
        grid = src[0]["grid"]
        folder,_ = exp.folders(cfg)
        spec = dict(exp.design(cfg,src),grid=grid)
        inputs[version],stages = exp.parents(folder,spec,"all")
        weights = np.array([grid[k]["weight"] for k in sorted(grid) for _ in grid[k]["origins"]])
        panels[version] = summarize([stages["controls"][k] for k in sorted(grid)],weights,spec["rule"])
    tests = {(v,k):t for v,s in panels.items() for k,t in s["comparisons"].items()}
    for label in ("main","mechanism","pooled"):
        p = {key:t["p"] for key,t in tests.items()
             if label=="pooled" or (key[1]=="direct")== (label=="main")}
        for key,score in holm(p).items():
            tests[key][label+"_holm"] = score
    ok = all(t["direct"]["net"]>0 and t["direct"]["main_holm"]<.05
             for t in (s["comparisons"] for s in panels.values()))
    return dict(parents=inputs,versions=panels,advance=ok)


def aggregate(args) -> None:
    folder,_ = exp.folders(args)
    path = folder/"effects.json"
    if args.phase=="effects":
        exp.seal(path,panels(args),args.verify)
    elif args.phase=="policy":
        check(args.part=="pilot" and signed(path)==panels(args), "Require all pilot audits")
        exp.seal(exp.plans.OUT/"policy.json",exp.method(),args.verify)
    else:
        check(args.phase=="admission" and args.part=="dev" and signed(path)==panels(args)
              and signed(path)["advance"] and signed(exp.plans.OUT/"policy.json")==exp.method(),
              "Blocked by the development comparison")
        data = dict(results=sha(path),method=sha(exp.plans.OUT/"policy.json"),
                    split=sha(exp.plans.OUT/"allocation.json"),advance=True)
        exp.seal(exp.plans.OUT/"admission.json",data,args.verify)
    print("Verified TwoRoom",args.part,args.phase,flush=True)


if __name__=="__main__":
    exp.run(exp.options(True),sys.modules[__name__])
