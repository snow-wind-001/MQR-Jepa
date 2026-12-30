"""Independently reconstruct raw plans and score the camera by single-update interaction."""
from __future__ import annotations

import argparse
from math import comb
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_raw_camera as physical
from analysis.mqr_jepa_intact_audit import TASKS, TRAIN, check, digest, read
from experiments import mqr_jepa_raw_feedback as trial

run, ref, native, sha, sim = trial.run, trial.reference, trial.native, trial.sha, trial.sim
NAMES = trial.NAMES
RING, OFF = map(NAMES.index,("ring","frozen"))
VIEWS = ("raw","local")


def choices(args) -> tuple:
    root,cache = trial.roots(args)
    source = read(root/"choices.json")
    check(source["design"]==sha(root/"design.json") and trial.design(args)==read(root/"design.json")
          and (args.pilot or read(root/"choices.verified.json")==dict(record=sha(root/"choices.json"))),
          "Unverified raw readout")
    opts = trial.options(args)
    path,recordings = native.roots(opts)
    receipt = read(path/"submitted.json")
    audit = read(path/"audit.json")
    check(receipt["design"]==sha(path/"design.json") and native.design(opts)==read(path/"design.json")
          and audit["submitted"]==sha(path/"submitted.json")
          and receipt["batches"].keys()==audit["batches"].keys()=={k for k,_,_ in native.batches(args.pilot)}
          and (args.pilot or all(read(path/(k+".verified.json"))==dict(record=sha(path/(k+".json")))
                                 for k in ("submitted","audit"))),"Unverified raw trajectories")
    return root,cache,source,recordings,receipt,sha(path/"audit.json")


def reconstruct(data, pilot: int) -> tuple:
    """Use time-ordered physical units and only raw slot zero from the earlier immutable decisions."""
    examples, equal = [],[]
    for key,_,_ in native.batches(pilot):
        old,observed,scale,*_ = run.material(data,key)
        active = observed["active"][:,0]
        u,_ = physical.reconstruct(observed["requests"][:,0],active,scale)
        raw = {k:v.copy() for k,v in observed.items()}
        for k in ("start","target","paths"):
            raw[k][:,5] = observed[k][:,0]
        raw["requests"][:,5:] = u
        examples.append(ref.descriptors(old,raw,scale))
        matches = np.ones(len(u),bool)
        for k in ("start","target","paths"):
            matches &= np.all((observed[k][:,0]==observed[k][:,5]).reshape(len(u),-1),axis=1)
        matches &= np.all((u==observed["requests"][:,5:]).reshape(len(u),-1),axis=1)
        equal.append(matches)
    return tuple(np.concatenate(v) for v in zip(*examples,strict=True)),np.concatenate(equal)


def verify(x: tuple, params: dict, outputs: dict, fallback: bool) -> float:
    """Reconstruct each proposal, including changes to only the committed support writes."""
    n = len(x[-1])
    check(outputs["actions"].shape==(n,len(NAMES)) and outputs["actions"].dtype==np.int64 and
          not outputs["actions"][:,0].any() and
          outputs["probabilities"].shape==(len(NAMES)-1,3,int(x[-1].sum()),5)
          and outputs["scores"].shape==(len(NAMES)-1,int(x[-1].sum()),5),"Unexpected decisions")
    peak = 0.
    for j,name in enumerate(NAMES[1:]):
        kind = name if name in params else "ring"
        p = np.stack([ref.infer(name,w,x[2],x[3],x[4:6])["probability"] for w in params[kind]])
        a,scores = ref.decision(p)
        decision = np.zeros(n,np.int64)
        if not fallback:
            decision[x[-1]] = a
        peak = max(peak,ref.gap(p,outputs["probabilities"][j],1.e-10,"Wrong raw probability"),
                   ref.gap(scores,outputs["scores"][j],1.e-10,"Incorrect raw reservation"))
        check(np.array_equal(decision,outputs["actions"][:,j+1]),"Wrong raw decision")
    return peak


def changed(data: dict, left: np.ndarray, right: np.ndarray, field: str) -> np.ndarray:
    """Use the common issued suffix only, even when raw and local choose the same candidate number."""
    x = data[field]
    check(left.shape==right.shape and left.ndim==1 and len(x)==len(left),"Mismatched camera pairs")
    i = np.arange(len(x))
    limit = np.minimum(data["stop"][i,left],data["stop"][i,right])
    delta = np.any(x[i,left]!=x[i,right],axis=-1)
    return (delta & (np.arange(26,51)<=limit[:,None])).any(1)


def align(raw: dict, trajectories: dict, a: np.ndarray, b: np.ndarray) -> dict:
    """Join separately executed proposals. Compare each arm with its ring and with the other view."""
    check(a.shape==b.shape==(len(raw["stop"]),len(NAMES)) and np.all((a>=0)&(a<5)&(b>=0)&(b<5))
          and not a[:,0].any() and not b[:,0].any(),"Illegal candidate")
    live = trajectories["active"][:,0]
    check(not a[~live].any() and not b[~live].any() and np.all((raw["stop"]>25)==live[:,None])
          and np.all(trajectories["active"][:,5:]==live[:,None])
          and all(np.array_equal(raw[k][:,0],trajectories[k][:,0]) for k in raw),
          "Unmatched physical reference or revived choice")
    data = {k:np.concatenate((raw[k],trajectories[k][:,5:]),axis=1)
            for k in ("success","sent","stop","effective")}
    index = (a,b+5)
    y = np.stack([np.take_along_axis(data["success"],u,1) for u in index],1)
    result = dict(action=np.stack((a,b),1),live=live,success=y)
    for field in ("sent","effective"):
        result[field] = np.stack([ref.changed(data,u,field,u[:,RING]) for u in index],1)
        result["cross_"+field] = np.column_stack(
            [changed(data,a[:,j],b[:,j]+5,field) for j in range(len(NAMES))])
    check(np.all((y==y[:,:,[RING]])|result["sent"]) and np.all((y[:,0]==y[:,1])|result["cross_sent"])
          and not (result["effective"]&~result["sent"]).any()
          and not (result["cross_effective"]&~result["cross_sent"]).any(),"Outcome without an issued change")
    return result


def collect(args, data, recordings: Path, receipt: dict, raw: np.ndarray, local: dict,
            equal: np.ndarray) -> dict:
    parts = []
    ids = [ref.INDEX.index(k) for k in ("local",*NAMES[1:])]
    corrected = local["action"][:,ids]-5
    check(np.array_equal(raw[equal],corrected[equal]),"Same physical plans gave different decisions")
    for j,(key,w,s) in enumerate(native.batches(args.pilot)):
        take = slice(16*j,16*(j+1))
        fields = ("success","stop",*native.finish.FIELDS)
        a = run.plan.get(recordings/(key+".npz"),receipt["batches"][key]["arrays"],fields)
        b = run.plan.get(data.cache/(key+".npz"),data.physical["batches"][key]["arrays"],(*fields,"active"))
        row = align(a,b,raw[take],corrected[take])
        row.update(origin=np.asarray(data.cfg["origins"][s],np.int64),weight=np.full(16,w),
                   equal=equal[take])
        parts.append(row)
    rows = combine(parts)
    check(np.array_equal(rows["origin"],local["origin"]) and np.array_equal(rows["weight"],local["weight"])
          and np.array_equal(rows["success"][:,1],local["success"][:,ids])
          and np.array_equal(rows["success"][:,0,0],local["success"][:,0])
          and np.array_equal(rows["live"],local["live"]) and
          len(set(rows["origin"][:,0]))==len(rows["live"])==(16 if args.pilot else 768),
          "Changed common support")
    return rows


def combine(rows: list) -> dict:
    return {k:np.concatenate([s[k] for s in rows]) for k in rows[0]}


def exact(values: np.ndarray) -> float:
    """Exact two-sided sign flips for integer magnitudes 0, 1 or 2. Zero terms cancel."""
    v = np.asarray(values)
    check(v.ndim==1 and np.issubdtype(v.dtype,np.integer) and np.isin(v,[-2,-1,0,1,2]).all(),
          "Expected paired first-hit contrasts")
    h = abs(int(v.sum()))
    if not h:
        return 1.
    n,m = (int((np.abs(v)==j).sum()) for j in (1,2))
    # When j twos are positive, the one-sided upper tail needs at least k positive ones.
    tails = [0]*(n+2)
    coefficient = 1
    for t in range(n,-1,-1):
        tails[t] = tails[t+1]+coefficient
        coefficient = coefficient*t//(n-t+1)
    ways = 0
    for j in range(m+1):
        k = (h+n+2*m-4*j+1)//2
        ways += comb(m,j)*tails[min(n+1,max(k,0))]
    return (2*ways)/(1<<(m+n))


def effects(rows: dict) -> np.ndarray:
    a,b = rows["success"].astype(np.int64).transpose(1,0,2)
    u,v = a[:,RING]-a[:,OFF],b[:,RING]-b[:,OFF]
    return np.column_stack((a[:,RING]-a[:,0],u,b[:,RING]-b[:,0],v,b[:,0]-a[:,0],v-u))


def statistics(tasks: list, draws: int = 10000) -> dict:
    """Stratify the resampling by task and fixed checkpoint. Never split the two camera outcomes."""
    rng = np.random.default_rng(164813)
    values = np.concatenate([effects(t) for t in tasks])
    boot = np.zeros((draws,values.shape[1]))
    for t in tasks:
        diff = effects(t)
        for w in TRAIN:
            s = diff[t["weight"]==w]
            check(len(s)==256,"Unbalanced camera panel")
            for start in range(0,draws,100):
                part = boot[start:start+100]
                part += s[rng.integers(len(s),size=(len(part),len(s)))].sum(1)
    check(len(values)==768*len(tasks),"Incomplete diagnostic allocation")
    boot /= len(values)
    table = {}
    for k,x,y in zip(trial.CONTRASTS,values.T,boot.T,strict=True):
        table[k] = dict(net=int(x.sum()),mean=float(x.mean()),interval=np.quantile(y,[.025,.975]).tolist(),
                        frequencies=np.bincount(x+2,minlength=5).tolist(),p=exact(x))
    order = sorted(table,key=lambda k:table[k]["p"])
    acc = 0.
    for i,k in enumerate(order):
        acc = min(1.,max(acc,(len(order)-i)*table[k]["p"]))
        table[k]["holm"] = acc
    return table


def summarize(rows: dict) -> dict:
    y,w,live = rows["success"],rows["weight"],rows["live"]
    result = dict(n=len(y),live=int(live.sum()),matched=int((rows["equal"]&live).sum()),cross={})
    for i,key in enumerate(VIEWS):
        controls = result[key] = {}
        for j,name in enumerate(NAMES):
            wins = y[:,i,j]
            controls[name] = dict(success=int(wins.sum()),after=int(wins[live].sum()),
                                  saved=int((y[:,i,RING]&~wins).sum()),lost=int((~y[:,i,RING]&wins).sum()),
                                  sent=int(rows["sent"][:,i,j].sum()),effective=int(rows["effective"][:,i,j].sum()),
                                  weights={str(t):int(wins[w==t].sum()) for t in TRAIN})
    for j,name in enumerate(NAMES):
        a,b = y[:,0,j],y[:,1,j]
        result["cross"][name] = dict(saved=int((b&~a).sum()),lost=int((a&~b).sum()),
                                     sent=int(rows["cross_sent"][:,j].sum()),
                                     effective=int(rows["cross_effective"][:,j].sum()))
    result["contrasts"] = {k:int(d.sum()) for k,d in zip(trial.CONTRASTS,effects(rows).T,strict=True)}
    result["by_weight"] = {}
    for t in TRAIN:
        mask = w==t
        counts = {k:rows[k][mask].sum(0).tolist() for k in
                  ("sent","effective","cross_sent","cross_effective")}
        result["by_weight"][str(t)] = dict(n=int(mask.sum()),live=int((mask&live).sum()),
                                            contrasts=effects(rows)[mask].sum(0).tolist(),
                                            views=list(VIEWS),methods=list(NAMES),**counts)
    return result


def audit(args) -> None:
    root,cache,record,recordings,receipt,sign = choices(args)
    previous,trained,report,_,data = trial.parents(args)
    x,equal = reconstruct(data,args.pilot)
    sent = run.fit.retrieve(cache/"decisions.npz",record["arrays"])
    params = {}
    for name,init in report["models"].items():
        params[name] = []
        for s in run.SEEDS:
            row = init[str(s)]
            step = row["selected"]
            w = run.fit.retrieve(trained/name/str(s)/(step+".npz"),row["candidates"][step]["weights"])
            params[name].append({k:t.astype(float) for k,t in w.items()})
    original = trial.features(data,args.pilot)
    check(record["data"]==run.fingerprints(original),"Changed raw decision data")
    delta = max(ref.gap(a,run.array(b),1.e-10,"Wrong raw features") for a,b in zip(x,original,strict=True))
    error = verify(x,params,sent,report["fallback"])
    # No diagnostic outcomes are used until all submitted predictions have been independently checked.
    book = read(previous/"outcomes.json")
    check(book["choices"]==sha(previous/"choices.json"),"Unbound corrected camera decisions")
    local = run.fit.retrieve(trained/"outcomes.npz",book["arrays"])
    rows = collect(args,data,recordings,receipt,sent["actions"],local,equal)
    stats = summarize(rows)
    arrays = run.fit.retain(cache/"outcomes.npz",rows,args.verify)
    again = choices(args)
    check(record==again[2] and sign==again[-1],"Camera input modified")
    sim.write(root/"outcomes.json",dict(choices=sha(root/"choices.json"),reference=sha(previous/"outcomes.json"),
              raw=sign,arrays=arrays,summary=stats,features=delta,prediction=error),args.verify)
    print("Verified paired raw and calibrated camera feedback",args.task,len(rows["live"]),flush=True)


def aggregate(verify: bool) -> None:
    rows,summaries,signatures = [],{},{}
    for task in TASKS:
        args = argparse.Namespace(task=task,pilot=0,nvidia=False)
        root,cache,_,_,_,native_sign = choices(args)
        rec = read(root/"outcomes.json")
        signatures[task] = sha(root/"outcomes.json")
        previous,_ = run.roots(args)
        check(rec["choices"]==sha(root/"choices.json") and rec["raw"]==native_sign
              and rec["reference"]==sha(previous/"outcomes.json") and
              read(root/"outcomes.verified.json")==dict(record=signatures[task]),"Missing repeated audit")
        data = run.fit.retrieve(cache/"outcomes.npz",rec["arrays"])
        summaries[task] = summarize(data)
        check(len(set(data["origin"][:,0]))==768 and rec["summary"]==summaries[task],"Inconsistent raw scores")
        rows.append(data)
    sim.write(run.src.OUT/"raw_feedback.json",dict(receipts=signatures,tasks=summaries,
              total=summarize(combine(rows)),effects=statistics(rows)),verify)
    print("Verified camera by update contrasts",flush=True)


if __name__=="__main__":
    args = run.direction.options(__doc__,True)
    if args.task=="all":
        aggregate(args.verify)
    else:
        audit(args)
