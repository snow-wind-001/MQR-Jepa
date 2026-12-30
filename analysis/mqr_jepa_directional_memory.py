"""Reconstruct prospective model choices independently, then score every native origin."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, TRAIN, check, digest, read
from experiments import mqr_jepa_directional_memory as run

paired, sha, sim, src = run.paired, run.sha, run.sim, run.src
HORIZONS = [5, 15, 20, 25]
MIX = np.array([0., .4, .35, .25])
INDEX = ("direct", "jepa", *run.METHODS)
FAMILY = ("direct", "jepa", "gru", "fifo", "plane", "swap", "signed", "commands", "ridge")
DRAWS = 10000


def bound(args) -> tuple:
    root, cache = run.roots(args)
    design = read(root/"design.json")
    check(design == run.design(args, design["gpu"]), "Unbound design")
    fit = read(root/"fit.json")
    selected = read(root/"choices.json")
    check(fit["design"] == sha(root/"design.json") and selected["fit"] == sha(root/"fit.json")
          and set(selected["methods"]) == set(run.METHODS) and set(fit["models"]) == set(run.LEARNED),
          "Unbound models or actions")
    if not args.pilot:
        for tag in ("fit", "choices"):
            check(read(root/(tag+".verified.json")) == dict(record=sha(root/(tag+".json"))),
                  "Both fits and both submissions required")
    return root, cache, fit, selected


def histories(x: dict, scale: list) -> tuple:
    """Recompute invariant scalars by directly walking from frame to frame."""
    u = x["requests"][:, 0].astype(float).reshape(len(x["history"]), 5, 5, -1)
    past = (x["history"]-np.asarray(scale[0])).astype(np.float32)
    past = (past/np.asarray(scale[1])).astype(np.float32).astype(float)
    z, g = (x[k].astype(float) for k in ("start", "goal"))
    left = z
    total = g-z
    old = np.zeros_like(g)

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b)/a.shape[1]

    def cos(a, b):
        return dot(a, b)/np.sqrt((dot(a, a)+1.e-6)*(dot(b, b)+1.e-6))

    denominator = dot(total, total)+.01
    rows = []
    for j in range(5):
        right = x["paths"][:, 0, j].astype(float)
        r, s, v, p = g-left, g-right, right-left, right-z
        logs = [np.log1p(dot(h,h)) for h in (total,r,s,v,p)]
        other = [cos(v,total), cos(v,r), cos(v,old), cos(p,total), dot(v,total)/denominator,
                 dot(p,total)/denominator, (dot(r,r)-dot(s,s))/denominator]
        rows.append(np.column_stack((u[:,j].mean(1), u[:,j,-1]-u[:,j,0], past.mean(1),
                                     u[:,j,0]-past[:,-1], *logs, *other)))
        left, old, past = right, v, u[:,j]
    q = np.stack((np.ones_like(x["pattern"]), x["pattern"]), 1).astype(float)
    return np.stack(rows, 1), x["axis"], q


def verify_fit(cache: Path, fit: dict, ctx: tuple, pilot: int) -> dict:
    errors = {}
    for split in ("fit", "validation"):
        x, y = run.part(ctx, split, pilot)
        record = fit["data"][split]
        check(record["descriptors"] == [digest(run.array(v)) for v in x]
              and record["targets"] == [digest(run.array(v)) for v in y]
              and record["counts"] == [run.array(v.sum(0)).tolist() for v in y[3:]],
              "Unverified fit data or mask")
    # Validation only. Match the GPU input quantization before independent double inference.
    inputs = tuple(run.array(t).astype(np.float32).astype(float) for t in x)
    target = [run.array(t).astype(np.float32).astype(float) for t in y[:3]]
    a,b,c,d = fit["scale"]
    standard = [(target[0]-a)/b,target[1]/c,target[2]/d]
    for k, items in fit["models"].items():
        seeds = ["linear"] if k == "ridge" else list(map(str, run.SEEDS))
        check(sorted(items) == sorted(seeds), "Missing initialization")
        errors[k] = 0.
        for seed, row in items.items():
            entries = row["candidates"]
            ids = range(3) if k == "ridge" else ((1,2) if pilot else run.STEPS)
            check(set(entries) == set(map(str,ids)), "Wrong update sequence")
            for j,entry in entries.items():
                check(sum(entry["terms"][1:]) == entry["error"], "Invalid validation criterion")
                weights = run.weights(cache,k,seed,dict(row,selected=j))
                pred = recover(k,weights,*inputs)
                terms = []
                for value,desired,ok in zip(pred,standard,y[3:],strict=True):
                    diff = np.abs(value-desired)[run.array(ok)]
                    terms.append(float(np.where(diff<.5,diff**2,diff-.25).sum()/max(len(diff),1)))
                rel = np.abs(np.asarray(terms)-entry["terms"])/(1.+np.abs(terms))
                errors[k] = max(errors[k],float(rel.max()))
                check(np.isfinite(rel).all() and rel.max()<1.e-5,"Incorrect validation loss "+k)
            best = min(ids, key=lambda j:entries[str(j)]["error"])
            check(str(best) == row["selected"], "Validation selection drift")
    return errors


def spin(z: np.ndarray, theta: np.ndarray, offset: int) -> np.ndarray:
    """Explicit pair axes, including the boundary between last and first channels."""
    y = z.copy()
    j = (np.arange(0, z.shape[-1], 2)+offset) % z.shape[-1]
    k = (j+1) % z.shape[-1]
    c, s = np.cos(theta), np.sin(theta)
    y[:,j] = c*z[:,j]-s*z[:,k]
    y[:,k] = c*z[:,k]+s*z[:,j]
    return y


def recover(method: str, weights: dict, x: np.ndarray, axis: np.ndarray, pattern: np.ndarray) -> tuple:
    """Independent NumPy execution at each prefix without accessing visual targets."""
    w = {k:np.asarray(v,dtype=float) for k,v in weights.items()}

    def layer(key, v):
        return v@w[key+".weight"].T+w.get(key+".bias", 0.)

    def sigmoid(a):
        return 1./(1.+np.exp(-a))

    y = ((x-w["center"])/w["scale"]).clip(-5., 5.)
    if method == "commands":
        y[..., -12:] = 0.
    rhs = (np.concatenate((y, np.ones_like(y[:, :, :1])), -1) if method=="ridge"
           else np.tanh(layer("code", y)))
    n, _, d = rhs.shape
    out = []
    for t in (1,3,4,5):
        q = pattern[:, :, :t]
        v = rhs[:, :t]
        total = q.sum(2, keepdims=True)/5.
        second = (q*q).sum(2, keepdims=True)/5.
        s = q@v/np.sqrt(5.)
        if method == "ridge":
            last = v[:, -1, None]
            base = v[:, -1]@w["base"]
            sign = np.concatenate((s, total*last), -1)
            slopes = (sign@w["odd"].reshape(axis.shape[-1],-1).T)
            even = np.concatenate((second*last, total**2*last), -1)@w["even"]
        else:
            if method == "fifo":
                pad = np.zeros_like(rhs)
                pad[:, :t] = v
                state = np.tanh(layer("mix", pad.reshape(n, -1)))
            elif method == "gru":
                state = np.zeros((n,d))
                for j in range(t):
                    ia, ib, ic = np.split(v[:,j]@w["cell.weight_ih"].T+w["cell.bias_ih"],3,1)
                    ha, hb, hc = np.split(state@w["cell.weight_hh"].T+w["cell.bias_hh"],3,1)
                    old = sigmoid(ib+hb)
                    state = old*state+(1.-old)*np.tanh(ic+sigmoid(ia+ha)*hc)
            elif method in ("last", "signed"):
                state = v[:, -1]
            elif method == "sum":
                state = v.sum(1)/np.sqrt(5.)
            else:
                state = np.zeros((n, d))
                state[:, ::2] = np.sqrt(2.)
                order = list(range(t))
                if method == "swap" and t >= 3:
                    order[1], order[2] = order[2], order[1]
                if method == "reset":
                    order = [t-1]
                for j in order:
                    a,b = np.split(v[:,j], 2, 1)
                    if method == "plane":
                        state = spin(state,(a+b)/np.sqrt(2.),0)
                    else:
                        state = spin(spin(state, a, 0),b,1)
                check(np.abs(np.square(state).sum(1)-d).max() < 1.e-12, "Ring norm drift")
            if method == "total":
                s = np.mean(v,1)[:,None]*total*np.sqrt(5.)
            if method != "signed":
                s = s*(1.+np.tanh(layer("modulation", state)))[:,None]
            slopes = layer("odd",s)
            base = layer("base",state)[:,0]
            c = layer("even",state)
            even = c[:,:1]*second[:,:,0]+c[:,1:]*total[:,:,0]**2
        out.append((base,(slopes*axis[:,None]).sum(-1),even))
    return tuple(np.stack(values,1) for values in zip(*out,strict=True))


def decision(odd: np.ndarray, even: np.ndarray) -> tuple:
    """Independent frozen rule for [initialization,origin,horizon,pattern]."""
    check(odd.ndim==4 and odd.shape[2:]==(4,2) and odd.shape==even.shape
          and np.isfinite(odd).all() and np.isfinite(even).all(), "Invalid scores")
    terms = np.stack((even+odd,even-odd),-1).reshape(*odd.shape[:2],4,4)
    score = np.einsum("mntc,t->mnc", terms, MIX)
    mean = score.mean(0)
    lcb = mean-score.std(0)-.02
    action = np.column_stack((np.zeros(len(mean)),lcb)).argmax(1)
    gain = np.column_stack((np.zeros(len(mean)),mean))[np.arange(len(mean)),action]
    return action,lcb,gain


def verify_choices(cache: Path, fit: dict, book: dict, x: tuple) -> tuple[dict,dict]:
    forecasts, errors = {}, {}
    a, b, c, d = fit["scale"]
    for name in run.METHODS:
        record = paired.unpack(cache/(name+".npz"),book["methods"][name])
        kind = name if name in run.LEARNED else "ring"
        models = []
        for seed, info in sorted(fit["models"][kind].items()):
            w = run.weights(cache, kind, seed, info)
            pred = recover(name, w, *x)
            models.append((a+b*pred[0], c*pred[1], d*pred[2]))
        base, odd, even = (np.stack(v) for v in zip(*models,strict=True))
        choice, score, gain = decision(odd,even)
        errors[name] = max(float(np.abs(v-record[k]).max()) for k,v in
                           dict(base=base,odd=odd,even=even,score=score,gain=gain).items())
        check(errors[name] < 2.e-10 and np.array_equal(choice, record["choice"]), "Response drift "+name)
        forecasts[name] = record
    return forecasts,errors


def read_plans(ctx: tuple, pilot: int) -> tuple:
    _, cfg, folder, book, _, _ = ctx
    history, rows = [], []
    for key, w, sl in src.batches(bool(pilot)):
        if pilot or key.startswith("diagnostic-"):
            raw = src.load(folder, key, book["batches"][key])
            history.append(histories(raw, cfg["scale"]))
            rows.append((key, w, cfg["origins"][sl], raw))
    return tuple(np.concatenate(v) for v in zip(*history, strict=True)),rows


def measured(ctx: tuple, plans: list, args) -> dict:
    """Open observations and original outcomes only after independently recovering all actions."""
    _, _, _, _, camera, images = ctx
    opts = argparse.Namespace(task=args.task, pilot=int(bool(args.pilot)), nvidia=False)
    _, _, _, _, physical, native = paired.visual.context(opts)
    batches = []
    for key, weight, origin, plans_raw in plans:
        raw = paired.unpack(physical/(key+".npz"), native["batches"][key]["arrays"])
        data = paired.unpack(camera/(key+".npz"), images["batches"][key])
        live = np.array(HORIZONS) <= raw["stop"][..., None]
        steps = np.arange(25) < raw["stop"][..., None]
        check(np.array_equal(live, data["present"]) and np.array_equal(live, raw["present"])
              and np.array_equal(plans_raw["commands"][steps],raw["sent"][steps]) and
              (raw["success"] | (raw["stop"]==25)).all(), "Invalid stopping or action record")
        first = np.minimum(raw["stop"],raw["stop"][:, :1])
        def changed(k):
            diff = (raw[k] != raw[k][:,:1]).any(3)
            return (diff & (np.arange(25) < first[...,None])).any(2)
        distances, actual = [], []
        for channel,floor in (("z",.01),("spatial",.001)):
            goal = data["target_"+channel].astype(float)
            start = np.square(data["start_"+channel].astype(float)-goal).mean(-1)
            image = data["observed_"+channel].astype(float)
            dist = np.square(image-goal[:,None,None]).mean(-1)
            actual.append(np.log((start[:,None,None]+floor)/(dist+floor)))
            distances.append(dist)
        goal = data["target_z"].astype(float)
        start = np.square(data["start_z"].astype(float)-goal).mean(-1)
        path = plans_raw["paths"][:,:,[0,2,3,4]].astype(float)
        predicted = np.log((start[:,None,None]+.01)/(np.square(path-goal[:,None,None]).mean(-1)+.01))
        batches.append(dict(weight=np.full(len(origin),weight), origins=np.asarray(origin),
                            success=raw["success"], stop=raw["stop"], valid=live, changed=changed("sent"),
                            effective=changed("effective"), z=distances[0], spatial=distances[1],
                            actual=np.mean(actual,0), z_progress=actual[0], spatial_progress=actual[1],
                            jepa=predicted))
    return {k:np.concatenate([v[k] for v in batches]) for k in batches[0]}


def hits(data: dict, choice: np.ndarray) -> dict:
    n = len(choice)
    i = np.arange(n)
    y = data["success"]
    chosen = y[i,choice]
    common = chosen & y[:,0]
    times = (data["stop"][i,choice]-data["stop"][:,0])[common]
    score = np.where(choice==0, y[:,0], y[:,1:].mean(1))
    result = dict(success=int(chosen.sum()), saved=int((chosen & ~y[:,0]).sum()),
                  lost=int((y[:,0] & ~chosen).sum()), choices=np.bincount(choice,minlength=5).tolist(),
                  changed=int(data["changed"][i,choice].sum()),
                  effective=int(data["effective"][i,choice].sum()), uniform_same_rows=float(score.sum()),
                  earlier=int((times<0).sum()), later=int((times>0).sum()),
                  simultaneous=int((times==0).sum()), commands=int(data["stop"][i,choice].sum()))
    result["by_weight"] = {str(w):int(chosen[data["weight"]==w].sum()) for w in np.unique(data["weight"])}
    result["distances"] = {}
    for j,t in enumerate(HORIZONS):
        ok = data["valid"][:,0,j] & data["valid"][i,choice,j]
        row = dict(n=int(ok.sum()))
        for k in ("z","spatial"):
            row[k] = dict(selected=paired.average(data[k][i,choice,j][ok]),
                          direct=paired.average(data[k][:,0,j][ok]))
        result["distances"][str(t)] = row
    check(int(y[:,0].sum())+result["saved"]-result["lost"] == result["success"], "Inconsistent wins")
    return result


def precision(data: dict, base: np.ndarray, odd: np.ndarray, even: np.ndarray) -> dict:
    y, valid = data["actual"], data["valid"]
    result = {}
    for j,t in enumerate(HORIZONS):
        single = valid[:,0,j]
        item = dict(base=int(single.sum()), base_mse=paired.average(((base[:,j]-y[:,0,j])**2)[single]))
        for r,(tag,a,b) in enumerate(paired.DIRECTIONS):
            if j==0 and r==1:
                continue
            pair = valid[:,a,j] & valid[:,b,j]
            triple = pair & single
            actual = .5*(y[:,a,j]-y[:,b,j])
            second = .5*(y[:,a,j]+y[:,b,j])-y[:,0,j]
            usable = pair & (actual!=0)
            v = np.sign(odd[:,j,r])*np.sign(actual)
            item[tag] = dict(paired=int(pair.sum()), triple=int(triple.sum()), informative=int(usable.sum()),
                             prediction_tie=int(((odd[:,j,r]==0) & pair).sum()),
                             agreement=paired.average(.5*(1.+v[usable])),
                             odd_mse=paired.average(((actual-odd[:,j,r])**2)[pair]),
                             even_mse=paired.average(((second-even[:,j,r])**2)[triple]),
                             zero_odd=paired.average((actual**2)[pair]),
                             zero_even=paired.average((second**2)[triple]))
        result[str(t)] = item
    return result


def summarize(data: dict, records: dict, pilot: int) -> tuple:
    n = len(data["origins"])
    check(n == (16 if pilot else 768) and len(np.unique(data["origins"][:,0]))==n, "Ineligible denominator")
    if not pilot:
        check(all(int((data["weight"]==w).sum()) == 256 for w in TRAIN), "Unbalanced diagnostic weights")
    jepa = data["jepa"]
    graded = jepa@MIX
    predicted = jepa.transpose(0,2,1)
    x = .5*(predicted[:,:,1::2]-predicted[:,:,2::2])
    z = .5*(predicted[:,:,1::2]+predicted[:,:,2::2])-predicted[:,:,:1]
    forecast = dict(jepa=precision(data,predicted[:,:,0],x,z))
    choices = dict(direct=np.zeros(n,int),jepa=graded.argmax(1))
    s = dict(jepa=graded[:,1:]-graded[:,:1])
    for name,item in records.items():
        forecast[name] = precision(data, *(item[k].mean(0) for k in ("base","odd","even")))
        choices[name], s[name] = item["choice"], item["score"]
    results = {name:hits(data, choices[name]) for name in INDEX}
    i = np.arange(n)
    observed = data["success"]
    for name,scores in s.items():
        result = results[name]
        tied = (scores.max(1)>0.) & ((scores==scores.max(1,keepdims=True)).sum(1)>1)
        fallback = np.where(tied,0,choices[name])
        result["tied_best"] = int(tied.sum())
        result["tie_fallback"] = int(observed[i,fallback].sum())
        for tag,a,b in paired.DIRECTIONS:
            subset = scores[:,a-1:b]
            chosen = np.column_stack((np.zeros(n),subset)).argmax(1)
            result[tag+"_only"] = int(observed[i,np.where(chosen>0,chosen+a-1,0)].sum())
    full = np.stack([choices[k] for k in INDEX],axis=1)
    success = np.take_along_axis(observed,full,1)
    extra = dict(origin=data["origins"],weight=data["weight"],action=full,success=success,
                 available=observed,stop=data["stop"],t25_valid=data["valid"][:,:,-1])
    sensitivity = {}
    for key in ("z_progress","spatial_progress"):
        truth = dict(actual=data[key], valid=data["valid"])
        comparison = dict(jepa=precision(truth,predicted[:,:,0],x,z))
        for method in ("ring","gru","signed","ridge"):
            comparison[method] = precision(truth,*(records[method][k].mean(0) for k in ("base","odd","even")))
        sensitivity[key] = comparison
    by_weight = {}
    for w in np.unique(data["weight"]):
        ix = data["weight"]==w
        truth = dict(actual=data["actual"][ix],valid=data["valid"][ix])
        comparison = dict(jepa=precision(truth,predicted[ix,:,0],x[ix],z[ix]))
        for method in ("ring","gru","signed","ridge"):
            comparison[method] = precision(truth,*(records[method][k].mean(0)[ix] for k in ("base","odd","even")))
        subset = {k:v[ix] for k,v in data.items()}
        comparison["distances"] = {k:hits(subset,choices[k][ix])["distances"]
                                   for k in ("jepa","ring","gru","signed","ridge")}
        by_weight[str(w)] = comparison
    summary = dict(n=n, names=list(INDEX), oracle=int(observed.any(1).sum()), by_weight=by_weight,
                   channel_sensitivity=sensitivity,
                   all_fail=int((~observed.any(1)).sum()), controls=results, predictions=forecast)
    return summary,extra


def exact(saved: int, lost: int) -> float:
    disagreements = saved+lost
    numerator = 2*sum(math.comb(disagreements,k) for k in range(min(saved,lost)+1))
    return min(1.,numerator/(1<<disagreements))


def effects(y: np.ndarray, w: np.ndarray, seed: int, draws: int = DRAWS) -> tuple:
    check(y.shape == (len(w), len(INDEX)) and y.dtype == np.bool_ and len(w)>0 and draws>0, "Bad outcomes")
    groups = [np.flatnonzero(w==k) for k in TRAIN]
    check(len(set(map(len,groups)))==1 and sum(map(len,groups))==len(w),"Wrong weights")
    rng = np.random.default_rng(seed)
    diffs = y[:, [INDEX.index("ring")]].astype(int)-y.astype(int)
    samples = []
    for i in range(0,draws,100):
        ix = np.concatenate([rng.choice(g, size=(min(100,draws-i),len(g))) for g in groups],1)
        samples.append(diffs[ix].mean(1))
    return diffs,np.concatenate(samples)


def compare(diff: np.ndarray, resampled: np.ndarray) -> dict:
    out = {}
    for j,name in enumerate(INDEX):
        v = diff[:,j]
        yes,no = int((v>0).sum()),int((v<0).sum())
        out[name] = dict(saved=yes,lost=no,delta=float(v.mean()),
                         ci=np.quantile(resampled[:,j],[.025,.975]).tolist(),p=exact(yes,no))
    return out


def score(args) -> None:
    root, cache, fit, selected = bound(args)
    ctx = run.upstream(args)
    validation_error = verify_fit(cache,fit,ctx,args.pilot)
    x, plans = read_plans(ctx,args.pilot)
    controls, errors = verify_choices(cache,fit,selected,x)
    # No diagnostic responses are needed for the preceding model or controller checks.
    data = measured(ctx,plans,args)
    summary,rows = summarize(data,controls,args.pilot)
    check(selected["baselines"]=={k:rows["action"][:,INDEX.index(k)].tolist() for k in ("direct","jepa")},
          "Unverified baseline selection")
    if not args.pilot:
        diff, draws = effects(rows["success"],rows["weight"],613859+list(TASKS).index(args.task))
        summary["contrasts"] = compare(diff,draws)
    report = dict(choices=sha(root/"choices.json"),outcomes=sim.store(cache/"outcomes.npz",rows,args.verify),
                  summary=summary, errors=errors,validation_error=validation_error)
    check(bound(args)[3] == selected, "Input alteration")
    sim.write(root/"outcomes.json",report,args.verify)
    print("Verified independent local response choices",args.task,summary["n"],flush=True)


def aggregate(verify: bool) -> None:
    all_diff, all_draws, tasks, sources = [], [], {}, {}
    for task in TASKS:
        args = argparse.Namespace(task=task, pilot=0, nvidia=False)
        root,cache,_,_ = bound(args)
        version = sha(root/"outcomes.json")
        check(read(root/"outcomes.verified.json")==dict(record=version),"Task has only one assessment")
        outcome = read(root/"outcomes.json")
        check(outcome["choices"]==sha(root/"choices.json"),"Unverified decision set")
        rows = paired.unpack(cache/"outcomes.npz", outcome["outcomes"])
        check(len(rows["weight"])==len(set(rows["origin"][:,0]))==768 and
              np.array_equal(rows["success"],np.take_along_axis(rows["available"],rows["action"],axis=1)),
              "Changed results or denominator")
        diff,draws = effects(rows["success"], rows["weight"], 613859+list(TASKS).index(task))
        check(compare(diff,draws) == outcome["summary"]["contrasts"],"Changed task effects")
        counts = {k:int(v.sum()) for k,v in zip(INDEX,rows["success"].T,strict=True)}
        check(counts == {k:v["success"] for k,v in outcome["summary"]["controls"].items()}, "Miscounted hits")
        tasks[task], sources[task] = counts, version
        all_diff.append(diff)
        all_draws.append(draws)
    comparisons = compare(np.concatenate(all_diff),np.mean(all_draws,0))
    ps = sorted(FAMILY,key=lambda k:comparisons[k]["p"])
    adjusted = np.maximum.accumulate([(len(ps)-j)*comparisons[k]["p"] for j,k in enumerate(ps)]).clip(0.,1.)
    totals = {name:sum(v[name] for v in tasks.values()) for name in INDEX}
    gate = totals["ring"]>totals["direct"] and sum(v["ring"]>=v["direct"] for v in tasks.values())>=3
    result = dict(tasks=tasks,counts=totals,origins=3072,gate=bool(gate),receipts=sources,
                  contrasts=comparisons,holm=dict(zip(ps,adjusted.tolist(),strict=True)))
    sim.write(src.OUT/"directional.json",result,verify)
    print("Verified four-task response model comparison", flush=True)


if __name__ == "__main__":
    flags = run.options(__doc__, True)
    if flags.task == "all":
        aggregate(flags.verify)
    else:
        score(flags)
