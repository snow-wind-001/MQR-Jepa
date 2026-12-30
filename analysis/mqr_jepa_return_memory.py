"""Independent reconstruction and paired evaluation of the readout after one real image."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_directional_memory as first
from analysis.mqr_jepa_intact_audit import TASKS, TRAIN, check, digest, read
from experiments import mqr_jepa_return_memory as run

sha, sim = run.sha,run.sim
INDEX = ("direct","local","jepa",*run.METHODS)


def bind(args) -> tuple:
    root,cache = run.roots(args)
    cfg = read(root/"design.json")
    fit = read(root/"fit.json")
    book = read(root/"choices.json")
    check(cfg==run.design(args,cfg["gpu"]) and cfg["gpu"]==sim.native.kernel.panel.environment()["gpu"]
          and fit["design"]==sha(root/"design.json") and book["fit"]==sha(root/"fit.json")
          and set(fit["models"])==set(run.net.KINDS) and set(book["methods"])==set(run.METHODS),
          "Wrong episodic fit")
    if not args.pilot:
        for k in ("fit","choices"):
            check(read(root/(k+".verified.json"))==dict(record=sha(root/(k+".json"))),
                  "Missing repeated training or selection")
    return root,cache,fit,book


def gap(expected: np.ndarray, observed: np.ndarray, threshold: float, message: str) -> float:
    check(expected.shape==observed.shape,"Mismatched array "+message)
    error = np.max(np.abs(expected.astype(float)-observed),initial=0.)
    check(np.isfinite(error) and error<=threshold,message)
    return float(error)


def descriptors(old: dict, new: dict, scale: np.ndarray) -> tuple:
    """Build support and observer by walking through the two forecasts separately."""
    before = first.histories(old,scale)[0]
    active = new["active"][:,0]
    row = np.flatnonzero(active)
    def change(u):
        x = u.astype(float)
        return (x-x[:,0,None])/.12
    initial = change(old["requests"])
    if not len(row):
        return before,initial,before[:0],initial[:0],before[:0],np.zeros((0,7)),active
    u = old["requests"][row,0].reshape(len(row),25,-1)
    history = (u[:,20:]*scale[1]).astype("f")
    history = (history+scale[0]).astype("f")
    check(np.array_equal(history,old["commands"][row,0,20:]),"History not physically issued")
    later = dict(history=history,goal=new["target"][row,5],start=new["start"][row,5],
                 requests=new["requests"][row,5:],paths=new["paths"][row,5:],
                 pattern=old["pattern"][row],axis=old["axis"][row])
    current = first.histories(later,scale)[0]
    z = later["start"].astype(float)
    e = z-old["paths"][row,0,-1].astype(float)
    length = np.mean(e*e,1)
    columns = [later["goal"].astype(float)-z]
    for p in later["paths"][:,0].transpose(1,0,2):
        columns.append(p.astype(float)-z)
        z = p.astype(float)
    v = [np.mean(e*c,1)/np.sqrt((.01+length)*(.01+np.mean(c*c,1))) for c in columns]
    return (before,initial,current,change(later["requests"]),before[row],
            np.column_stack((*v,np.log1p(length))),active)


def verify_split(data: run.Inputs, report: dict, split: str, pilot: int) -> tuple:
    blocks, early, late, jepa = [],[],[],[]
    for key,_,_,view in run.split_batches(pilot,split):
        old,new,scale,*_ = run.material(data,key)
        values = descriptors(old,new,scale)
        mask = np.zeros(len(old["history"]),bool)
        mask[view] = True
        live = mask[values[-1]]
        blocks.append(tuple(t[mask if j in (0,1,6) else live] for j,t in enumerate(values)))
        if split=="diagnostic":
            d = new["paths"][:,5:,-1].astype(float)-new["target"][:,5,None].astype(float)
            jepa.extend(np.square(d).sum(-1).argmin(1)[view].tolist())
        else:
            y = run.plan.get(data.cache/(key+".npz"),data.physical["batches"][key]["arrays"],
                             ("success","stop","active"))
            check(np.array_equal(y["active"],new["active"]),"Stage eligibility changed")
            early.append(y["stop"][view,:5]<=25)
            late.append(y["success"][mask&values[-1],5:])
    x = tuple(np.concatenate(a) for a in zip(*blocks,strict=True))
    rebuilt,y = run.dataset(data,pilot,split)
    check(report["input"]==run.fingerprints(rebuilt),"Changed prospective inputs")
    differences = [gap(v,t.numpy(),2.e-12,"Incorrect input feature") for v,t in zip(x,rebuilt,strict=True)]
    if split=="diagnostic":
        check(y is None and report["baselines"]==dict(jepa=jepa,local=[0]*len(jepa)),
              "Different ordering or added diagnostic supervision")
        return x,None,differences
    labels = np.concatenate(early),np.concatenate(late)
    check([digest(v) for v in labels]==report["labels"]==run.fingerprints(y)
          and len(x[2])==report["active"],"Noncausal target or wrong split")
    return x,labels,differences


def infer(mode: str, weights: dict, base: np.ndarray, delta: np.ndarray,
          prior: tuple | None = None) -> dict:
    """Explicit real-valued matrix calculations, including a separate Gram solve per episode."""
    w = {k:v.astype(float) for k,v in weights.items()}
    kind = mode if mode in run.net.KINDS else "ring"
    def layer(label,x):
        return x@w[label+".weight"].T+w.get(label+".bias",0.)
    def logistic(x):
        return 1./(1.+np.exp(-x))
    def encode(x,extra,is_key):
        n,a = extra.shape[:2]
        if not n:
            return np.empty((0,a,16))
        v = ((x-w["mean"])/w["scale"]).clip(-5.,5.)
        if kind=="commands":
            v[...,-12:] = 0.
        if is_key and mode=="mismatch":
            v[:,[1,2],:-12] = v[:,[2,1],:-12]
        if kind=="history":
            joined = np.concatenate((np.repeat(v[:,None],a,1),extra),axis=-1)
            return np.tanh(layer("cache",joined.reshape(n,a,-1)))
        q = layer("event",v)[:,None]+(1.+np.tanh(layer("interaction",v))[:,None])*layer("alternative",extra)
        q = np.tanh(q).reshape(n*a,5,16)
        if kind=="fifo":
            state = np.tanh(layer("cache",q.reshape(n*a,-1)))
        elif kind=="last":
            state = q[:,-1]
        elif kind=="sum":
            state = q.sum(1)/np.sqrt(5.)
        elif kind=="gru":
            state = np.zeros((n*a,16))
            for t in range(5):
                r,z,g = np.split(q[:,t]@w["gru.weight_ih"].T+w["gru.bias_ih"],3,1)
                rr,zz,gg = np.split(state@w["gru.weight_hh"].T+w["gru.bias_hh"],3,1)
                mix = logistic(z+zz)
                state = mix*state+(1.-mix)*np.tanh(g+logistic(r+rr)*gg)
        else:
            origin = np.tile([np.sqrt(2.),0.],(n*a,8))
            state = origin
            for t in ([0,2,1,3,4] if mode=="swap" and is_key else range(5)):
                if mode=="reset" and is_key:
                    state = origin
                even,odd = np.split(.65*q[:,t],2,1)
                state = first.spin(state,even,0)
                state = first.spin(state,odd,0 if kind=="plane" else 1)
            state = state-origin
        return state.reshape(n,a,16)
    h = encode(base,delta,False)
    logit = layer("value.2",np.tanh(layer("value.0",h)))[...,0]
    beta = np.zeros_like(logit)
    extra = np.zeros_like(logit)
    if prior is not None and mode not in ("static","commands","frozen"):
        support,measurement = prior
        if kind in ("history","constant"):
            beta.fill(1. if kind=="history" else .5)
        elif len(h):
            keys = encode(support,np.zeros_like(delta[:,:1]),True)[:,0]/4.
            system = np.eye(16)+keys[:,:,None]*keys[:,None,:]
            dual = np.linalg.solve(system,keys[:,:,None])
            beta = ((h/4.)@dual)[...,0]
            if mode=="negative":
                measurement = measurement*np.array([-1.]*6+[1.])
        extra = np.sum(np.tanh(layer("read",h))*measurement[:,None],-1)*beta
    return dict(probability=logistic(logit+extra),initial=logistic(logit),adjustment=extra,beta=beta)


def loss(v: np.ndarray, y: np.ndarray) -> float:
    if not len(v):
        return 0.
    a = np.mean(np.square(v-y))
    d = y.astype(float)
    pred = v[:,1:]-v[:,:1]
    return float(a+2.*np.mean((pred-(d[:,1:]-d[:,:1]))**2))


def validation(args, data: run.Inputs, fit: dict, cache: Path) -> tuple:
    train,_,a = verify_split(data,fit["inputs"]["fit"],"fit",args.pilot)
    x,y,b = verify_split(data,fit["inputs"]["validation"],"validation",args.pilot)
    raw = np.concatenate((train[0],train[2])).astype("f").astype(float)
    norm = (raw.mean((0,1)),raw.std((0,1)).clip(.025,None))
    expected = ("1","2") if args.pilot else ("40","100","200")
    selected,errors = {},{}
    check(fit["fallback"]==(len(train[2])==0),"Wrong empty-fit policy")
    for mode,records in fit["models"].items():
        check(set(records)==set(map(str,run.SEEDS)),"Wrong initialization list")
        selected[mode] = []
        worst = 0.
        for seed in map(str,run.SEEDS):
            row = records[seed]
            checkpoints = row["candidates"]
            check(set(checkpoints)==set(expected) and row["selected"]==
                  min(expected,key=lambda t:checkpoints[t]["terms"][2]),"Wrong validation snapshot")
            for step in expected:
                item = checkpoints[step]
                w = run.fit.retrieve(cache/mode/seed/(step+".npz"),item["weights"])
                check(row["parameters"]==sum(v.size for k,v in w.items() if k not in ("mean","scale")),
                      "Wrong parameter count")
                for key,value in zip(("mean","scale"),norm):
                    gap(w[key],value,3.e-5,"Incorrect training statistics")
                early = infer(mode,w,x[0],x[1])["probability"]
                late = infer(mode,w,x[2],x[3],x[4:6])["probability"]
                s,t = loss(early,y[0]),loss(late,y[1])
                worst = max(worst,gap(np.asarray((s,t,.25*s+t)),np.asarray(item["terms"]),1.e-5,
                                      "Validation loss mismatch"))
                if step==row["selected"]:
                    selected[mode].append(w)
        errors[mode] = worst
    return selected,dict(fit_inputs=a,validation_inputs=b,loss=errors)


def decision(prob: np.ndarray) -> tuple:
    diff = prob[:,:,1:]-prob[:,:,:1]
    utility = diff.mean(0)-np.sqrt(np.mean((diff-diff.mean(0))**2,axis=0))-.01
    scores = np.column_stack((np.zeros(len(utility)),utility))
    return scores.argmax(1),scores


def verify_submissions(cache: Path, book: dict, models: dict, x: tuple, fallback: bool) -> tuple:
    live = x[-1]
    n = len(live)
    choices = dict(direct=np.zeros(n,np.int64),local=np.full(n,5,np.int64),
                   jepa=np.asarray(book["baselines"]["jepa"])+5)
    forecasts,errors = {},{}
    for name in run.METHODS:
        kind = name if name in models else "ring"
        values = run.fit.retrieve(cache/(name+".npz"),book["methods"][name])
        check(set(values)=={"action","scores","probability","initial","beta","adjustment"},
              "Unexpected policy output")
        responses = [infer(name,w,x[2],x[3],x[4:6]) for w in models[kind]]
        probs = np.stack([row["probability"] for row in responses])
        predicted,score = decision(probs)
        errors[name] = dict(scores=gap(score,values["scores"],1.e-10,"Wrong action advantage"))
        for key in responses[0]:
            errors[name][key] = gap(np.stack([v[key] for v in responses]),values[key],1.e-10,
                                    "Independent response failed "+name+"/"+key)
        action = np.zeros(n,np.int64)
        if not fallback:
            action[live] = predicted
        check(np.array_equal(values["action"],action),"Unverified individual choice")
        choices[name] = action+5
        forecasts[name] = values["probability"].mean(0)
    return np.stack([choices[k] for k in INDEX],axis=-1),forecasts,errors


def changed(record: dict, arms: np.ndarray, field: str, base: int | np.ndarray) -> np.ndarray:
    """Compare only issued commands up to the earlier stop. Suffix slot zero is step 26."""
    i = np.arange(len(arms))[:,None]
    left = record[field][i,arms]
    anchor = np.broadcast_to(base,(len(arms),))[:,None]
    right = record[field][i,anchor]
    stop = np.minimum(record["stop"][i,arms],record["stop"][i,anchor])
    common = np.arange(26,51)<=stop[...,None]
    return (np.any(left!=right,axis=-1)&common).any(-1)


def collect(args,data: run.Inputs,action: np.ndarray,x: tuple) -> dict:
    pieces = []
    for key,w,s,_ in run.split_batches(args.pilot,"diagnostic"):
        signature = data.physical["batches"][key]["arrays"]
        obs = run.plan.get(data.cache/(key+".npz"),signature,("success","stop","active","sent","effective"))
        pieces.append(dict(**obs,origin=np.asarray(data.cfg["origins"][s],np.int64),
                           weight=np.full(len(obs["success"]),w,np.int64)))
    data = {k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    success,stop,active = (data[k] for k in ("success","stop","active"))
    check(np.array_equal(active[:,0],x[-1]) and np.array_equal(active[:,5:],np.repeat(x[-1][:,None],5,1))
          and np.all(success[~active[:,0],5:]) and np.all(stop[~active[:,0],5:]<=25)
          and np.all((stop>25)==active) and np.all(success|(stop==50))
          and (action[:,0]==0).all() and (action[:,1]==5).all() and (action[:,1:]>=5).all()
          and (action[:,1:]<=9).all() and (action[~x[-1],1:]==5).all(),"Outcome or eligibility mismatch")
    return dict(origin=data["origin"],weight=data["weight"],live=x[-1],action=action,
                all_hits=success,success=np.take_along_axis(success,action,axis=1),
                stops=np.take_along_axis(stop,action,axis=1),
                changed=changed(data,action,"sent",5),effective=changed(data,action,"effective",5),
                raw_changed=changed(data,action,"sent",0),
                from_ring=changed(data,action,"sent",action[:,INDEX.index("ring")]),
                from_ring_effective=changed(data,action,"effective",action[:,INDEX.index("ring")]))


def effects(rows: dict, task: str, draws: int = 10000) -> tuple:
    y,w = rows["success"],rows["weight"]
    check(y.shape==(len(w),len(INDEX)) and y.dtype==np.bool_,"Wrong control panel")
    rng = np.random.default_rng(673901+list(TASKS).index(task))
    split = [np.flatnonzero(w==k) for k in TRAIN]
    check(len(set(map(len,split)))==1 and sum(map(len,split))==len(y),"Unbalanced weights")
    pairs = y[:,[INDEX.index("ring")]].astype(int)-y.astype(int)
    comparisons = np.column_stack((pairs,y[:,1].astype(int)-y[:,0].astype(int)))
    batches = []
    for i in range(0,draws,100):
        indices = np.concatenate([rng.choice(g,(min(100,draws-i),len(g))) for g in split],axis=1)
        batches.append(comparisons[indices].mean(1))
    return comparisons,np.concatenate(batches)


def contrasts(d: np.ndarray, sampled: np.ndarray) -> dict:
    result = {}
    for j,name in enumerate((*INDEX,"local_minus_direct")):
        pos,neg = int(np.sum(d[:,j]>0)),int(np.sum(d[:,j]<0))
        result[name] = dict(saved=pos,lost=neg,net=pos-neg,delta=float(d[:,j].mean()),
                            ci=np.quantile(sampled[:,j],[.025,.975]).tolist(),p=first.exact(pos,neg))
    return result


def changed_pairs(rows: dict, j: int) -> dict:
    """How often the primary policy and a comparator sent different actions before either hit."""
    a = INDEX.index("ring")
    revised = rows["live"] & (rows["action"][:,j]!=rows["action"][:,a])
    issued,applied = rows["from_ring"][:,j],rows["from_ring_effective"][:,j]
    delta = rows["success"][:,a].astype(int)-rows["success"][:,j].astype(int)
    check(not np.any(issued&~revised) and not np.any(applied&~issued)
          and not np.any((delta!=0)&~issued), "Terminal difference without distinct issued commands")
    return dict(choice=int(revised.sum()),sent=int(issued.sum()),effective=int(applied.sum()),
                saved=int(np.sum(issued&(delta>0))),lost=int(np.sum(issued&(delta<0))),
                net_per_change=float(delta[issued].mean()) if issued.any() else None)


def summarize(rows: dict, forecasts: dict) -> dict:
    live,w = rows["live"],rows["weight"]
    y = rows["all_hits"][live,5:].astype(float)
    controls = {}
    for j,name in enumerate(INDEX):
        u = rows["action"][:,j]
        success = rows["success"][:,j]
        values = dict(count=int(success.sum()),after=int(success[live].sum()),
                      versus_ring=changed_pairs(rows,j),
                      selected=np.bincount(u[live],minlength=10).tolist(),
                      issued=int(rows["changed"][:,j].sum()),effective=int(rows["effective"][:,j].sum()),
                      changed_vs_raw=int(rows["raw_changed"][:,j].sum()),
                      weights={str(k):dict(total=int((w==k).sum()),hits=int(success[w==k].sum()),
                                          live=int((live&(w==k)).sum())) for k in TRAIN})
        if name in forecasts and len(y):
            p = forecasts[name]
            e = p-y
            which = u[live]-5
            values.update(brier=float((e**2).mean()),contrast=float(((e[:,1:]-e[:,:1])**2).mean()),
                          chosen_brier=float((e[np.arange(len(e)),which]**2).mean()))
        controls[name] = values
    return dict(n=len(w),live=int(live.sum()),first=int((~live).sum()),
                oracle=int(rows["all_hits"][:,5:].any(-1).sum()),
                uniform=float(rows["all_hits"][:,5:].mean(-1).sum()),
                revise_only=float(rows["all_hits"][:,6:].mean(-1).sum()),controls=controls)


def audit(args) -> None:
    root,cache,fit,book = bind(args)
    data = run.parents(args)
    models,errors = validation(args,data,fit,cache)
    x,_,errors["inputs"] = verify_split(data,book,"diagnostic",args.pilot)
    choice,forecasts,errors["decisions"] = verify_submissions(cache,book,models,x,fit["fallback"])
    rows = collect(args,data,choice,x)
    stats = summarize(rows,forecasts)
    if not args.pilot:
        stats["contrasts"] = contrasts(*effects(rows,args.task))
    values = run.fit.retain(cache/"outcomes.npz",rows,args.verify)
    check(bind(args)[-1]==book,"Changed a decision during replay")
    sim.write(root/"outcomes.json",dict(choices=sha(root/"choices.json"),arrays=values,errors=errors,
                                       summary=stats),args.verify)
    print("Verified independent episodic value responses",args.task,stats["n"],flush=True)


def aggregate(verify: bool) -> None:
    tasks,receipts,paired,draws = {},{},{},{}
    for task in TASKS:
        args = argparse.Namespace(task=task,pilot=0,nvidia=False)
        root,cache,_,_ = bind(args)
        receipts[task] = sha(root/"outcomes.json")
        book = read(root/"outcomes.json")
        check(read(root/"outcomes.verified.json")==dict(record=receipts[task])
              and book["choices"]==sha(root/"choices.json"),"Unaudited input")
        rows = run.fit.retrieve(cache/"outcomes.npz",book["arrays"])
        check(len(rows["success"])==len(set(rows["origin"][:,0]))==768
              and np.array_equal(rows["success"],np.take_along_axis(rows["all_hits"],rows["action"],axis=1)),
              "Duplicated origins or unexecuted actions")
        paired[task],draws[task] = effects(rows,task)
        check(book["summary"]["contrasts"]==contrasts(paired[task],draws[task]),"Changed task paired effects")
        tasks[task] = {k:int(v.sum()) for k,v in zip(INDEX,rows["success"].T,strict=True)}
        check(tasks[task]=={k:v["count"] for k,v in book["summary"]["controls"].items()},
              "Inconsistent per-task counts")
    overall = {name:sum(t[name] for t in tasks.values()) for name in INDEX}
    comparisons = contrasts(np.concatenate(list(paired.values())),np.mean(list(draws.values()),0))
    order = sorted(run.FAMILY,key=lambda k:comparisons[k]["p"])
    holm = np.maximum.accumulate([(len(order)-j)*comparisons[k]["p"] for j,k in enumerate(order)]).clip(0.,1.)
    advance = overall["ring"]>max(overall["local"],overall["direct"]) and sum(
        a["ring"]>=a["local"] for a in tasks.values())>=3
    sim.write(run.src.OUT/"returns.json",dict(n=3072,tasks=tasks,receipts=receipts,counts=overall,
              contrasts=comparisons,holm=dict(zip(order,holm.tolist(),strict=True)),advance=advance),verify)
    print("Verified combined single-innovation comparison",flush=True)


if __name__=="__main__":
    flags = run.direction.options(__doc__,True)
    if flags.task=="all":
        aggregate(flags.verify)
    else:
        audit(flags)
