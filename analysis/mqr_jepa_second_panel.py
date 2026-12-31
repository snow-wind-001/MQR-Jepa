"""Rebuild both E1 suffix selectors and test final outcomes by recording, across fixed weights."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_content_update as image
from analysis import mqr_jepa_return_memory as reference
from analysis import mqr_jepa_secant_physics as native
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from analysis.mqr_jepa_marker_panel import exact
from experiments import mqr_jepa_second_panel as run

METHODS, NAMES = run.METHODS, run.NAMES
sha, signed = run.sha, run.signed
RNG, REPEATS = 250889, 10000


def parameters(fitted: Path, report: dict) -> dict:
    """Use the original validation snapshot. No selection is possible on the public replay."""
    result = {}
    for kind in reference.run.net.KINDS:
        rows = []
        for seed in reference.run.SEEDS:
            row = report["models"][kind][str(seed)]
            step = row["selected"]
            rows.append(run.fit.retrieve(fitted/kind/str(seed)/(step+".npz"),row["candidates"][step]["weights"]))
        result[kind] = rows
    return result


def descriptions(data: run.Dialogue, requests: np.ndarray) -> tuple:
    """Compute nominal features independently, never using the production controller."""
    a,b = data.first,data.second
    def features(source):
        n = len(source.start)
        x = dict(requests=source.blocks[:,None],history=source.history,start=source.start,goal=source.goal,
                 paths=source.path[:,None],pattern=np.zeros((n,5)),axis=np.zeros((n,2)))
        return reference.first.histories(x,data.scale)[0]
    check(np.array_equal(run.temporal.replay.inverse(a.blocks,data.scale)[:,20:],b.history)
          and np.array_equal(requests[:,0],b.blocks), "Unexecuted memory or changed proposal")
    delta = (requests.astype(float)-b.blocks[:,None])/.12
    innovation = b.start.astype(float)-a.path[:,-1].astype(float)
    energy = np.mean(innovation**2,axis=1)
    path = np.concatenate((b.start[:,None],b.path),axis=1).astype(float)
    basis = np.concatenate(((b.goal.astype(float)-path[:,0])[:,None],np.diff(path,axis=1)),axis=1)
    cov = np.mean(innovation[:,None]*basis,axis=2)
    directions = cov/np.sqrt((energy[:,None]+.01)*(np.mean(basis*basis,axis=2)+.01))
    return features(b),delta,(features(a),np.column_stack((directions,np.log1p(energy))))


def rebuild(data: run.Dialogue, local: bool, observed: str, saved: dict, weights: dict, fallback: bool) -> tuple:
    content = {k:v for k,v in saved.items() if k not in ("choices","probability","utility")}
    peak = image.verify(run.content_inputs(data),local,observed,content)
    requests = image.paired.physical.alternative.proposals(data.second.blocks)
    inputs = descriptions(data,requests)
    n = len(requests)
    choice = [np.zeros(n,np.int64),*content["choice"].T]
    error = 0.
    for j,label in enumerate(reference.run.METHODS):
        rows = weights.get(label,weights["ring"])
        probability = np.stack([reference.infer(label,w,*inputs)["probability"] for w in rows])
        chosen,utility = reference.decision(probability)
        choice.append(np.zeros(n,np.int64) if fallback else chosen)
        for name,array in (("probability",probability),("utility",utility)):
            error = max(error,reference.gap(array,saved[name][j],1.e-10,"Wrong "+label+" "+name))
    chosen = np.column_stack(choice)
    check(np.array_equal(chosen,saved["choices"]), "Selected a different control")
    all_plans = np.stack([run.temporal.replay.inverse(x,data.scale) for x in requests.transpose(1,0,2,3)],1)
    return all_plans[np.arange(n)[:,None],chosen],peak,error


def audit(args, choices: dict) -> dict:
    _, cache = run.paths(args)
    _, fitted, report = run.parents(args)
    weights = parameters(fitted,report)
    records = {}
    for _,item in run.entries(args):
        saved = run.fit.retrieve(cache/"choices"/(item.key+".npz"),choices[item.key])
        check(np.array_equal(saved["slots"],item.slots) and np.array_equal(saved["first"],item.first),
              "Changed eligible rows or prefix")
        plans, gaps = [], []
        for j,v in enumerate(item.views):
            tag = run.content.VIEWS[j]+"_"
            view = {k[len(tag):]:y for k,y in saved.items() if k.startswith(tag)}
            u,err1,err2 = rebuild(v,bool(j),item.stamps[j],view,weights,report["fallback"])
            plans.append(u)
            gaps.append([err1,err2])
        if plans:
            check(digest(np.concatenate(plans,axis=1))==digest(saved["commands"]),
                  "Changed issued sequence")
        else:
            check(set(saved)=={"first","slots"} and not item.slots.size, "Unexpected second dispatch")
        records[item.key] = dict(active=item.slots.tolist(),max_errors=gaps,first=digest(item.first),
                                 commands=digest(saved["commands"]) if plans else None)
        print("Audited both suffixes",item.key,flush=True)
    return records


def independent(env, task: str, f, slot: int, draw: int, source: list, u: np.ndarray) -> tuple:
    if task=="pusht":
        e,t = source
        i = int(np.asarray(f["ep_offset"][e]).item())+t
        env.reset(seed=draw+slot)
        env._set_state(f["state"][i].copy())
        goal = f["state"][i+25]
        env._set_goal_state(goal.copy())
    else:
        goal = native.restore(env,f,task,slot,source)
    rows = []
    for command in u:
        hit, step = native.step(env,task,goal,command)
        rows.append(step)
        if hit:
            break
    return hit,{k:np.stack([x[k] for x in rows]) for k in ("position","effective","inner")}


def pairs() -> dict:
    """The primary and mechanism families contain disjoint contrasts."""
    result = {}
    for main in run.MAIN:
        sensor, method, _ = main.split("_")
        for arm in METHODS:
            other = sensor+"_"+arm
            if arm=="direct" or (arm.startswith(method+"_") and other!=main):
                result[main+"_minus_"+other] = (main,other,"primary" if arm=="direct" else "mechanism")
    return result


def comparisons() -> dict:
    result = pairs()
    for a,b in (("local_direct","raw_direct"), ("local_value_ring","raw_direct")):
        result[a+"_minus_"+b] = (a,b,"descriptive")
    for main in run.MAIN:
        start,method,_ = main.split("_")
        other = start+"_"+method+"_frozen"
        direct = start+"_direct"
        result[other+"_minus_"+direct] = (other,direct,"descriptive")
    return result


def common(a: np.ndarray, b: np.ndarray, stop: np.ndarray) -> np.ndarray:
    check(a.shape==b.shape and a.shape[:2]==(len(stop),50), "Unaligned trajectories")
    return np.any(np.any(a!=b,axis=-1)&(np.arange(50)[None]<stop[:,None]),axis=1)


def compress(table: dict, command: np.ndarray) -> dict:
    index = table["lookup"]
    hits, stops = table["hit"][index],table["stop"][index]
    check(hits.dtype==np.bool_ and index.shape==(len(command),len(NAMES)) and np.all(hits|(stops==50))
          and np.all((stops>=1)&(stops<=50)) and np.all(np.minimum(stops,26)==np.minimum(stops[:,:1],26)),
          "Unmatched first hits")
    differences = {}
    for name,(a,b,_) in comparisons().items():
        i,j = index[:,NAMES.index(a)],index[:,NAMES.index(b)]
        t = np.minimum(table["stop"][i],table["stop"][j])
        changed = common(command[:,NAMES.index(a)],command[:,NAMES.index(b)],t)
        applied = common(table["applied"][i],table["applied"][j],t)
        identical = (table["hit"][i]==table["hit"][j]) & (table["stop"][i]==table["stop"][j])
        check(np.all(changed|identical) and np.all(applied|identical) and not np.any(applied&~changed),
              "Unexplained action effect")
        differences[name] = dict(issued=int(changed.sum()),applied=int(applied.sum()))
    return dict(hits=hits.tolist(),stops=stops.tolist(),actions=differences,unique=len(table["hit"]))


def check_cell(env, task: str, f, item: run.Entry, x: dict, table: dict) -> dict:
    """Match each distinct plan to a separate simulation and both Direct arms to the released data."""
    n,width = len(item.starts),len(NAMES)
    command = np.zeros((n,width,50,item.first.shape[-1]),np.float32)
    command[:,:,:25] = item.first[:,None]
    if len(item.slots):
        command[item.slots,:,25:] = x["commands"]
    peak = 0.
    r = 0
    for i,origin in enumerate(item.starts):
        labels = {}
        for j,plan in enumerate(command[i]):
            stamp = digest(plan)
            k = labels.get(stamp)
            if k is None:
                k = labels[stamp] = r
                r += 1
                stop = int(table["stop"][k])
                horizon = 50 if i in item.slots else 25
                hit, details = independent(env,task,f,i,item.draw,origin,plan[:horizon])
                check(table["hit"][k]==hit and len(details["inner"])==stop
                      and np.isfinite(table["position"][k]).all(), "Wrong terminal event")
                for field,other in (("position","position"),("applied","effective"),("inner","inner")):
                    gap = np.max(abs(table[field][k,:stop]-details[other]))
                    check(gap<=(1.e-8 if task=="cube" and field!="inner" else 0.)
                          and not table[field][k,stop:].any(), "Physical replay differs "+field)
                    peak = max(peak,float(gap))
            check(table["lookup"][i,j]==k,"Inexact cross-row or action reuse")
            if j in (0,len(METHODS)):
                row = item.baselines[j//len(METHODS)]
                t = int(row["stops"][i])
                check(t==table["stop"][k] and table["hit"][k]==row["hits"][i]
                      and np.array_equal(plan[:t],row["sent"][i,:t])
                      and run.study.fork.same_path(table["position"][k,:t],row["positions"][i,:t],task),
                      "Different Direct trajectory")
    check(r==len(table["stop"]), "Spurious duplicate or unexecuted plan")
    return dict(starts=item.starts,peak=peak,**compress(table,command))


def controls(args, choices: dict, execution: dict) -> dict:
    _,cache = run.paths(args)
    records = {}
    with run.native.simulator(args.task) as env:
        for f,item in run.entries(args):
            x = run.fit.retrieve(cache/"choices"/(item.key+".npz"),choices[item.key])
            table = run.fit.retrieve(cache/"execution"/(item.key+".npz"),execution[item.key])
            records[item.key] = check_cell(env,args.task,f,item,x,table)
            print("Independently executed paired plans",item.key,flush=True)
    return records


def holm(p: dict) -> dict:
    order = sorted(p,key=p.get)
    bound,output = 0.,{}
    for i,k in enumerate(order):
        check(0.<=p[k]<=1., "Bad p value")
        bound = min(1.,max(bound,p[k]*(len(order)-i)))
        output[k] = bound
    return output


def clusters(episodes: np.ndarray, hits: np.ndarray) -> tuple:
    check(episodes.ndim==1 and len(episodes)==len(hits) and hits.ndim==2, "Wrong source dimensions")
    _, index, widths = np.unique(episodes,return_inverse=True,return_counts=True)
    sums = np.zeros((len(widths),hits.shape[1]),np.int64)
    np.add.at(sums,index.reshape(-1),hits.astype(np.int64))
    check(np.array_equal(hits.sum(0),sums.sum(0)), "Lost repeated sources")
    return sums,widths


def sample(rng: np.random.Generator, sums: np.ndarray, widths: np.ndarray, n: int) -> np.ndarray:
    draws = []
    for i in range(0,n,100):
        ids = rng.integers(len(widths),size=(min(100,n-i),len(widths)))
        draws.append(sums[ids].sum(1)/widths[ids].sum(1)[:,None])
    return np.vstack(draws)


def decode(hits: np.ndarray, stops: np.ndarray) -> dict:
    check(hits.shape==stops.shape and np.all(hits|(stops==50)), "Invalid terminal evidence")
    return {k:dict(success=int(x.sum()),steps=int(t.sum()),active=int((t>25).sum()),
                   last_step_hit=int((x&(t==50)).sum()))
            for k,x,t in zip(NAMES,hits.T,stops.T,strict=True)}


def attribution(hits: np.ndarray, main: str) -> dict:
    camera, method, _ = main.split("_")
    y = {k:x.astype(int) for k,x in zip(NAMES,hits.T,strict=True)}
    base,local,frozen = y["raw_direct"],y[camera+"_direct"],y[camera+"_"+method+"_frozen"]
    terms = dict(camera=local-base,without_update=frozen-local,measured=y[main]-frozen)
    check(np.array_equal(sum(terms.values()),y[main]-base), "Non-additive effect")
    return {k:int(v.sum()) for k,v in terms.items()}


def summarize(groups: dict) -> dict:
    rng = np.random.default_rng(RNG)
    tasks,by_seed,tables = {},{},[]
    samples,sy,all_hits,source_ids = [],[],[],[]
    for task,entries in groups.items():
        episodes = np.asarray([e for row in entries for e,_ in row["starts"]])
        y,t = [np.concatenate([np.asarray(x[k]) for x in entries]) for k in ("hits","stops")]
        check(y.shape==t.shape==(900,len(NAMES)) and y.dtype==np.bool_, "Wrong task size")
        starts = np.asarray([s for row in entries for s in row["starts"]])
        check(np.array_equal(starts[:300],starts[300:600]) and np.array_equal(starts[:300],starts[600:]),
              "Unpaired release weights")
        source_ids.extend((task,int(e)) for e in episodes)
        weights = y.reshape(3,300,len(NAMES)).sum(axis=1)
        by_seed[task] = weights
        sums,widths = clusters(episodes,y)
        samples.append(sample(rng,sums,widths,REPEATS))
        sy.append(sums)
        all_hits.append(y)
        tables.extend(entries)
        tasks[task] = dict(n=len(y),sources=len(widths),arms=decode(y,t),
                           weights={k:v.tolist() for k,v in zip(NAMES,weights.T,strict=True)},
                           attribution={m:attribution(y,m) for m in run.MAIN})
    rates = np.mean(samples,axis=0)
    y = np.concatenate(all_hits)
    t = np.concatenate([np.asarray(e["stops"]) for e in tables])
    totals = np.concatenate(sy)
    tests = {}
    for name,(a,b,family) in comparisons().items():
        i,j = NAMES.index(a),NAMES.index(b)
        gap = totals[:,i]-totals[:,j]
        delta = y[:,i].astype(int)-y[:,j].astype(int)
        per_weight = sum(k[:,i]-k[:,j] for k in by_seed.values())
        check(per_weight.sum()==delta.sum()==gap.sum(), "Mismatched cluster contrast")
        record = dict(family=family,net=int(delta.sum()),difference=float(delta.mean()),
                      interval=np.percentile(rates[:,i]-rates[:,j],[2.5,97.5]).tolist(),
                      rescued=int((delta>0).sum()),lost=int((delta<0).sum()),
                      weights=per_weight.tolist(),weight_p=exact(per_weight.tolist()),
                      sources=len(gap),nonzero_source_totals=int(np.count_nonzero(gap)),
                      changed_sources=len({source_ids[i] for i in np.flatnonzero(delta)}),
                      source_p=exact(gap.tolist()))
        for k in ("issued","applied"):
            record[k] = sum(e["actions"][name][k] for e in tables)
        tests[name] = record
    for family in ("primary","mechanism","pooled"):
        subset = {k:v["source_p"] for k,v in tests.items()
                  if v["family"]!="descriptive" and (family=="pooled" or family==v["family"])}
        for k,p in holm(subset).items():
            tests[k][family+"_holm"] = p
    return dict(n=len(y),sources=len(totals),arms=decode(y,t),tasks=tasks,comparisons=tests,
                unique=sum(c["unique"] for c in tables),attribution={m:attribution(y,m) for m in run.MAIN})


def aggregate(args) -> None:
    check(not args.pilot and args.task=="all","Full verified public panel required")
    folder,_ = run.paths(args)
    registrations,groups = {},{}
    for task in (TASKS if args.backend=="mesa" else ("reacher",)):
        args.task = task
        record = folder/("design-"+task+".json")
        check(read(record)==run.design(args), "Unrecognized inputs")
        for stage in ("choices","audit","execution","controls"):
            cells,stamp = run.parent(args,stage)
            check(signed(folder/(stage+"-"+task+".json"))["inputs"]==registrations.get(task,{}),
                  "Audit chain changed")
            registrations.setdefault(task,{})[stage] = stamp
        groups[task] = [cells[run.study.kernel.name(task,w,d)] for w,d in run.grid(args)]
    report = summarize(groups)
    run.seal(folder/"effects.json",dict(inputs=registrations,seed=RNG,draws=REPEATS,report=report),args.verify)
    print("Verified complete matched suffix comparison",args.backend,flush=True)


if __name__=="__main__":
    args = run.options(True)
    if args.phase=="aggregate":
        aggregate(args)
    else:
        run.pipeline(args,audit if args.phase=="audit" else controls)
