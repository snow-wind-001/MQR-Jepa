"""Independent weighted solves, support influence and paired UR5 command scoring."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_real_shape as old
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_real_robust as exp
from experiments import mqr_jepa_real_signed as plans

OUTPUT = plans.BASE/"robust_results.json"
MODE = ("ring", "swap", "sum", "ema", "last", "fifo", "pool")
ARMS = ("plain", "robust", "permuted", "balanced", "endpoint", "both", "crossfit")


def load(key: str, receipt: dict) -> dict:
    with np.load(exp.CACHE/(key+".npz"), allow_pickle=False) as fp:
        a = {k:fp[k] for k in fp.files}
    check({k:digest(v) for k,v in a.items()} == receipt, "Plan changed")
    return a


def weights(x: np.ndarray) -> tuple[np.ndarray, float]:
    peak = np.sqrt(np.max((x*x).sum(2),1))
    m = np.median(peak)
    cap = float(m+6.*1.4826*np.median(np.abs(peak-m)))
    return np.minimum(1.,cap/np.maximum(peak,1.e-20))**4, cap


def influence(src: dict) -> dict:
    ids, u = src["starts"], src["raw"][:,:25]
    j = np.nonzero(ids[:,1])[0]
    y = u[j]
    seq = np.concatenate((u[j-1,-5:],y),1)
    pos = src["score_state"]
    check(np.array_equal(ids[j,0], ids[j-1,0]) and np.all(ids[j,1]-ids[j-1,1]==25)
          and np.array_equal(y,src["raw"][j-1,25:]), "Crossed a support boundary")
    ew, threshold0 = weights(u)
    w, threshold = weights(seq)
    jump = seq[:,5]-seq[:,4]
    series = dict(all30=seq, future25=y, shape=old.normalize(y), jump=jump,
                  displacement=pos[j,5]-pos[j-1,4])
    groups = {}
    for e in np.unique(ids[:,0]):
        mask = ids[j,0] == e
        groups[int(e)] = dict(segments=int(mask.sum()), max_norm=float(np.linalg.norm(u[ids[:,0]==e], axis=2).max()),
                              weights=w[mask].tolist(), starts=ids[j[mask],1].tolist(), **{
                              name:float(np.square(v[mask]).sum()/np.square(v).sum()) for name,v in series.items()})
    worst = jump.astype(float)**2
    return dict(episodes={str(k):v for k,v in groups.items()}, segments=len(j),
                thresholds=[threshold0,threshold], effective=[float(a.sum()**2/(a@a)) for a in (ew,w)],
                discounted=[int((a<1).sum()) for a in (ew,w)],
                max_jump_fraction=float(worst.sum(1).max()/worst.sum()))


def features(x: np.ndarray, past: np.ndarray, mean: np.ndarray, scale: float) -> dict:
    rows = old.design(x,past,mean,scale)
    a = past[:,:4]
    rows["pool"] = np.column_stack((rows["last"],a.mean(1),np.square(a).sum((1,2))))
    return {k:rows[k] for k in MODE}


def solve(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    z = np.sqrt(w[:,None])
    return old.ols(x*z,y*z)


def rebuild(src: dict, saved: dict, scale: float) -> tuple[dict, list, float]:
    ids, u = src["starts"], src["raw"][:,:25]
    j = np.flatnonzero(ids[:,1])
    ep = ids[j,0]
    y, past = u[j], u[j-1,20:25]
    dx = src["z"][:,5].astype(float)-src["z"][:,0]
    ew, a = weights(u)
    w, b = weights(np.concatenate((past,y),axis=1))
    groups = np.unique(ep)
    inv = np.array([1./np.count_nonzero(ep==e) for e in ep])
    perm = torch.randperm(len(w), generator=torch.Generator().manual_seed(74349)).numpy()
    one = np.ones(len(w))
    masks = np.vstack([one,w,w[perm],inv,one,w,w,*[ep!=e for e in groups]])
    end = old.ols(dx,u.sum(1))
    new = solve(dx,u.sum(1),ew)
    oof = np.zeros((len(j),2))
    for f in range(4):
        keep = ids[:,0]%4 != f
        h = old.ols(dx[keep],u[keep].sum(1))
        oof[ep%4==f] = dx[j[ep%4==f]]@h/25.
    train = features(dx[j],past,y.mean(1),scale)
    cross = features(dx[j],past,oof,scale)
    heads = dict(endpoint=end, robust_endpoint=new, cross=oof, groups=groups, weights=masks, endpoint_w=ew,
                 thresholds=np.array([a,b]))
    centered = old.normalize(y).reshape(len(y),50)
    for key in MODE:
        heads[key] = np.stack([solve(cross[key] if i==6 else train[key],centered,weights)
                               for i,weights in enumerate(masks)])
    check(set(heads)==set(saved) and len(groups)==79, "Failed treatment coverage")
    delta = max(np.max(np.abs(v-saved[k])) for k,v in heads.items())
    check(delta<1.e-9, f"Head disagreement {delta}")
    return heads, groups.tolist(), float(delta)


def check_actions(live: dict, stored: dict, heads: dict, stats: np.ndarray, scale: float) -> float:
    x = live["goal"].astype(float)-live["start"]
    past = live["previous"]*stats[1]+stats[0]
    check(np.array_equal(live["ids"], stored.pop("ids")) and set(stored)==set(MODE), "Wrong query")
    worst = 0.
    for name, ix in (("endpoint", [0,1,2,3,*range(6,86)]), ("robust_endpoint", [4,5])):
        target = x@heads[name]
        rows = features(x,past,target/25.,scale)
        for key in MODE:
            a = rows[key]@heads[key][ix]
            pred = a.reshape(-1,len(x),25,2)
            pred = pred-pred.mean(2, keepdims=True)+target[None,:,None]/25.
            actual = stored[key][ix]
            worst = max(worst,np.abs(pred-actual).max(),np.abs(actual.sum(2)-target).max())
    check(worst<1.e-10,"Unexplained robust correction")
    return float(worst)


def score(group: str, ids: np.ndarray, proposals: dict, observed: dict, prior: dict) -> dict:
    main = {method+"_"+arm:v[i] for method,v in proposals.items() for i,arm in enumerate(ARMS)}
    main.update(ring=main["ring_robust"], decay=prior["decay"], zero=prior["zero"], uniform=prior["uniform"])
    result = old.score(group,ids,main,observed)
    lo, hi = plans.REGIMES[group]
    y = observed["raw"][(observed["starts"][:,0]>=lo)&(observed["starts"][:,0]<hi),25:]
    by_episode = {}
    for name, data in proposals.items():
        mse = np.square(data[len(ARMS):]-y).mean((2,3))
        by_episode[name] = np.stack([mse[:,ids[:,0]==e].mean(1) for e in range(lo,hi)],1)
    return dict(metrics=result,leave=by_episode)


def summary(cells: list[dict], groups: list[int]) -> dict:
    report = old.summarize([c["metrics"] for c in cells])
    metrics = {m:np.mean([c["metrics"]["methods"][m]["step"] for c in cells],0)
               for m in report["methods"]}
    ids = np.array(report["episodes"])
    comparison, deleted = {}, {}
    denom = metrics["zero"].mean()
    reps = np.random.default_rng(46273).integers(len(ids),size=(10000,len(ids)))
    for name in MODE:
        losses = np.mean([c["leave"][name] for c in cells],0)
        ratios = losses.mean(1)/denom
        deleted[name] = dict(values=ratios.tolist(), min_episode=groups[int(np.argmin(ratios))],
                             max_episode=groups[int(np.argmax(ratios))], median=float(np.median(ratios)))
        plain, robust = metrics[name+"_plain"], metrics[name+"_robust"]
        gain = plain-robust
        l = int(np.argmin(gain))
        comparison[name] = dict(gain=float(gain.mean()/denom), improved=int((gain>0).sum()),
                                worst_episode=int(ids[l]), worst_increase=float(-gain[l]/denom),
                                ci=np.quantile(gain[reps].mean(1)/metrics["zero"][reps].mean(1),[.025,.975]).tolist())
    return dict(report,leave=deleted,improvement=comparison)


def run(verify: bool) -> None:
    rec = read(exp.OUTPUT)
    check(rec["code"] == exp.sources() and rec["methods"] == list(MODE) and rec["treatments"] == list(ARMS),
          "Missing groups")
    original = read(exp.parent.OUTPUT)
    ref = plans.reference_data()
    support = influence(ref["support"])
    results, err, groups = {}, {}, None
    for label, row in rec["cells"].items():
        view, w = label.split("-s")
        src, live = plans.evidence(rec["gpu"], view, int(w), ref)
        scale = float(np.linalg.norm(src["statistics"][1])/np.sqrt(2.))
        heads, g, delta = rebuild(src,load(label+"-fit",row["fit"]),scale)
        check(groups is None or groups==g, "Changed deleted episodes")
        groups = g
        results[label], err[label] = {}, dict(head=delta)
        for group, obs in live.items():
            key = label+"-"+group
            actions = load(key,row["groups"][group])
            err[label][group] = check_actions(obs,actions,heads,src["statistics"],scale)
            prior = old.saved(key,original["cells"][label]["groups"][group])
            truth = ref["validation" if group=="validation" else "test"]
            results[label][group] = score(group,obs["ids"],actions,truth,prior)
        print("Verified robust fits", label, flush=True)
    check(len(results)==6,"Missing recordings")
    table = {g:summary([v[g] for v in results.values()],groups) for g in plans.REGIMES}
    metrics = {k:{g:v[g]["metrics"] for g in v} for k,v in results.items()}
    plans.frames.save(OUTPUT,dict(parent=e1.sha256_file(exp.OUTPUT), code=e1.sha256_file(Path(__file__)),
                                  support=support, errors=err, removed=groups, summary=table, groups=metrics),verify)
    print("Verified all robust decisions",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
