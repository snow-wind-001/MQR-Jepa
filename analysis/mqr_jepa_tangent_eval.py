"""Independent physical-coordinate derivatives and matched response contrasts."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_tangent_fit as checked
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_tangent_eval as run

geo,replay = checked.geo,checked.replay


def project(d: np.ndarray) -> np.ndarray:
    """Four blockwise constants with zero total and exactly five terminal zeros."""
    x = np.stack([d[:,j:j+5].sum(1)/5. for j in (0,5,10,15)],axis=1)
    y = np.zeros_like(d)
    y[:,:20] = (x-d[:,:20].sum(1,keepdims=True)/20.).repeat(5,axis=1)
    return y


def central(x: dict, mode: str, method: str, weights: dict, coeff: list) -> np.ndarray:
    """High-order endpoint check from actual physical requests, with a stopped visual path."""
    u = x["actions"].astype(float)
    d = project((u[:,1]-u[:,2])*.5)
    world = np.diff(np.concatenate((x["start"][:,None],x["nominal"]),1),axis=1)
    visible = geo.valid(x["initial"])[:,None,None]
    def forward(alpha):
        path = geo.inputs(x["initial"],x["last"],u[:,0]+alpha*d,*coeff)
        return replay.forward(weights,mode,np.where(visible,path,0.),world,method)[0]
    h = 1.e-4
    return (8.*(forward(h/2)-forward(-h/2))-(forward(h)-forward(-h)))/(6.*h)


def metrics(estimate: np.ndarray, truth: np.ndarray) -> dict:
    """Zero signals contribute to the MSE and the all-row cosine denominator."""
    if not len(estimate) or estimate.ndim!=2 or estimate.shape[1]!=4 or estimate.shape!=truth.shape:
        raise ValueError("Expected paired four-coordinate responses")
    dot = (estimate*truth).sum(-1)
    pred = np.linalg.norm(estimate,axis=1)
    target = np.linalg.norm(truth,axis=1)
    live = (pred>1.e-8)&(target>1.e-8)
    cosine = np.divide(dot,pred*target,out=np.zeros_like(dot),where=live)
    err = (estimate-truth)**2
    return dict(n=len(estimate),mobility=int((target>1.e-8).sum()),defined=int(live.sum()),
                mse=float(err.mean()),translation=float(err[:,:2].mean()),orientation=float(err[:,2:].mean()),
                zero=float((truth**2).mean()),cosine=float(cosine.mean()),
                active_cosine=float(cosine[live].mean()) if live.any() else None,
                active_positive=float((dot[live]>0.).mean()) if live.any() else None)


def rank_hits(estimated: np.ndarray, y: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Other recordings are compared at the identical within-recording time only."""
    if (estimated.shape!=y.shape or estimated.ndim!=3 or estimated.shape[1:]!=(5,4)
            or ok.shape!=estimated.shape[:2] or ok.dtype!=np.bool_):
        raise ValueError("Expected ordered recordings by five window positions")
    hits = np.zeros_like(ok)
    for j in range(5):
        ids = np.flatnonzero(ok[:,j])
        if not len(ids):
            continue
        v = y[ids,j]
        d = ((estimated[ids,j,None]-v[None])**2).sum(-1)
        diag = d.diagonal().copy()
        np.fill_diagonal(d,np.inf)
        hits[ids,j] = diag<d.min(1)
    return hits


def forecast_metrics(x: dict, forecast: np.ndarray) -> tuple:
    y = x["truth"][:,-1].reshape(-1,5,4)
    predicted = forecast[:,-1].reshape(y.shape)
    ok = x["valid"][:,-1].reshape(y.shape[:2])
    check((ok.sum(1)>0).all(),"A recording has no endpoint")
    rows = ((y-predicted)**2).mean(-1)
    mse = (rows*ok).sum(1)/ok.sum(1)
    hit = rank_hits(predicted,y,ok)
    y, predicted = y[ok],predicted[ok]
    heading = lambda z:np.angle(1.+geo.pair(z[:,2:]))
    err = abs(np.angle(np.exp(1j*(heading(y)-heading(predicted)))))*180./np.pi
    ratio = np.var(predicted,axis=0).mean()/np.var(y,axis=0).mean()
    return dict(n=len(y),mse=float(mse.mean()),retrieval=float(hit.sum()/ok.sum()),
                variance=float(ratio),angle=float(err.mean()),
                translation=float(np.linalg.norm(predicted[:,:2]-y[:,:2],axis=1).mean()*16.)),mse


def verify(packet: dict, trajectories: dict, alternate: dict, param: dict, mode: str,
           method: str, coeff: list) -> dict:
    def gap(ref,trial):
        return float(abs(ref-trial).max())
    q = replay.forward(param,mode,trajectories["geometry"],trajectories["increments"],method)
    worst = max(gap(q[0],packet["ordinary"]),gap(q[1],packet["states"]))
    peak = 0.
    for part,(x,y) in alternate.items():
        for k in range(3):
            pred = replay.forward(param,mode,y["geometry"][:,k],y["increments"],method)[0]
            worst = max(worst,gap(pred,packet[part+"_pose"][:,k]))
        analytic = central(x,mode,method,param,coeff)
        peak = max(peak,gap(analytic,packet[part+"_velocity"]),
                   gap(analytic[:,-1],packet[part+"_control"]))
    check(worst<1.e-8 and peak<1.e-6,"Independent prediction or derivative mismatch")
    return dict(output=worst,derivative=peak)


def paired_scores(packet: dict, group: str, row: dict, actual: dict) -> tuple:
    values,errors = {},{}
    pred = packet[group+"_pose"]
    velocity = packet[group+"_velocity"]
    for k in (0,2,3,4):
        keep = row["valid"][:,1,k]&row["valid"][:,2,k]
        if not keep.any():
            continue
        y = row["truth"][keep,:,k]
        p = pred[keep,:,k]
        truth = (y[:,1]-y[:,2])*.5
        full = (p[:,1]-p[:,2])*.5
        estimate = velocity[keep,k] if k<4 else packet[group+"_control"][keep]
        t = str(5*(k+1))
        endpoints = actual["observed"][keep,1:,(0,2,3,4).index(k),0]
        both = (endpoints[:,:,7]>0).all(1)
        shift = np.linalg.norm(endpoints[both,0,:2]-endpoints[both,1,:2],axis=1)
        values[t] = dict(jvp=metrics(estimate,truth),finite=metrics(full,truth),
                         ordinary=float(((y[:,1:]-p[:,1:])**2).mean()),
                         pusher_n=len(shift),pusher=np.quantile(shift,[.5,.95]).tolist() if len(shift) else [])
        errors[t] = dict(jvp=((estimate-truth)**2).mean(-1),finite=((full-truth)**2).mean(-1),
                         zero=(truth**2).mean(-1),indices=np.flatnonzero(keep))
    return values,errors


def contrast(rows: list[np.ndarray], seed: int=981276) -> dict:
    """Within-weight paired resampling, treating the three released weights as fixed."""
    if not rows or any(a.ndim!=1 or not len(a) or not np.isfinite(a).all() for a in rows):
        raise ValueError("Missing paired error")
    gen = np.random.default_rng(seed)
    draws = np.zeros(10000)
    mean = []
    for d in rows:
        draws += d[gen.integers(len(d),size=(10000,len(d)))].mean(1)/len(rows)
        mean.append(float(d.mean()))
    return dict(mean=float(np.mean(mean)),means=mean,interval=np.quantile(draws,[.025,.975]).tolist())


def combined(cells: list, parts: list[str], pilot: int) -> dict:
    effects = {}
    for part in parts:
        out = {}
        for time in ("20","25"):
            if any(time not in v["ring"][part] for v in cells):
                check(bool(pilot),"No jointly observable relevant horizon")
                continue
            for key in ("jvp","finite"):
                panel = {}
                for other in ("uniform","zero","gru","span","last","plane","sum","path","global",
                              "reset","swap","no_dream","current"):
                    diffs = []
                    for item in cells:
                        left = item["ring"][part][time]
                        right = item[other if other!="zero" else "ring"][part][time]
                        check(np.array_equal(left["indices"],right["indices"]),"Different valid subsets")
                        diffs.append(left[key]-right[key if other!="zero" else "zero"])
                    panel[other] = contrast(diffs)
                out[time+"_"+key] = panel
        effects[part] = out
    values = [item["ring"]["ordinary"] for item in cells]
    old = [item["uniform"]["ordinary"] for item in cells]
    size = {len(v) for v in values+old}
    check(len(size)==1,"Different source count")
    # Each standard recording is reused under all three weights.
    gap = contrast([np.mean(values,axis=0)-np.mean(old,axis=0)])
    ratio = float(np.mean(values)/np.mean(old))
    approved = False
    if not pilot:
        main = effects["diagnostic"]["25_jvp"]
        approved = ratio<=1.05 and all(main[k]["mean"]<0. for k in ("uniform","zero"))
    return dict(effects=effects,ordinary=gap,ratio=ratio,passes_prediction=approved)


def main() -> None:
    a,gpu = run.train.options(),run.archive.bind()
    source = run.sources(a.pilot,gpu)
    design,bundle = source[:2]
    root,cache = run.paths(a.pilot)
    report = signed(root/"submitted.json")
    check(design==read(root/"design.json") and report["design"]==sha(root/"design.json"),
          "Wrong input set")
    stats,cells,sigs = {},[],{}
    for w in design["weights"]:
        raw = run.train.ordinary(w,bundle,"fit" if a.pilot else "evaluation")
        models = {k:run.restore(source,w,k) for k in run.train.VARIANTS}
        coeff = models["ring"][-1]
        x = geo.assemble(*raw,coeff)
        alternate = {}
        for part in design["parts"]:
            observed = run.train.paired(w,bundle,part)
            alternate[part] = (observed,checked.paired(observed,np.asarray(coeff)))
        outcomes = {}
        for name,(model,method) in run.MODES.items():
            key = f"{w}-{name}"
            packet = run.archive.retrieve(cache/(key+".npz"),report["records"][key])
            params = models[model][1]
            gap = verify(packet,x,alternate,params,run.train.VARIANTS[model],method,coeff)
            metrics,errors = forecast_metrics(x,packet["ordinary"])
            result = dict(ordinary=metrics,gap=gap)
            cell = dict(ordinary=errors)
            for part,(orig,y) in alternate.items():
                result[part],cell[part] = paired_scores(packet,part,y,orig)
            outcomes[name] = cell
            stats[key] = result
            arrays = dict(ordinary=errors)
            for p in design["parts"]:
                for t,row in cell[p].items():
                    arrays.update({p+"_"+t+"_"+k:v for k,v in row.items()})
            sigs[key] = run.archive.retain(cache/"errors"/(key+".npz"),arrays,a.verify)
        print("Verified paired response and deployment Jacobian",w,flush=True)
        cells.append(outcomes)
    check(set(report["records"])==set(stats),"Missing ablation")
    final = combined(cells,design["parts"],a.pilot)
    run.seal(root/"audit.json",dict(submitted=sha(root/"submitted.json"),rows=sigs,
             summary=stats,**final),a.verify)


if __name__=="__main__":
    main()
