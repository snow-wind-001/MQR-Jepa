"""Full-prefix CPU verification of the associations, block order and readout interventions."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_recording as source
from analysis import mqr_jepa_transport as previous
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_local_association as run

sha,old = run.sha,run.old
FITS = ("ring","none","latest","single","sum","lag","swap","no_jepa","unmeasured","absolute")
PROBES = ("off","reorder","reset","frozen")
SEED = 304979


def keys(x: np.ndarray, mode: str) -> np.ndarray:
    """Independent two-coordinate rotations. Unaffected components are never moved."""
    b,t,d = x.shape
    q = x/np.sqrt(5.)
    if mode in ("sum","lag"):
        rows = []
        for j in range(t):
            if mode=="lag":
                a = np.zeros_like(q)
                a[:,:j+1] = q[:,j::-1]
                a = a.reshape(b,-1)
            else:
                a = q[:,:j+1].sum(axis=1)
            h = np.column_stack((a,np.ones(b)))
            rows.append(h/np.linalg.norm(h,axis=1)[:,None])
        result = np.stack(rows,axis=1)
    else:
        result = np.empty((b,t,d+1))
        state = np.zeros((b,d))
        pole = np.ones(b)
        for j in range(t):
            if mode=="swap" and j==2:
                state,pole = result[:,0,:-1].copy(),result[:,0,-1].copy()
                indices = (2,1)
            else:
                indices = (j,)
            for i in indices:
                length = np.linalg.norm(q[:,i],axis=1)
                axis = q[:,i]/np.where(length>0.,length,1.)[:,None]
                angle = np.arctan(length)
                c,s = np.cos(angle),np.sin(angle)
                value = np.einsum("bi,bi->b",axis,state)
                state = state+((c-1.)*value+s*pole)[:,None]*axis
                pole = c*pole-s*value
            result[:,j] = np.column_stack((state,pole))
    check(np.max(abs(np.linalg.norm(result,axis=2)-1.))<2.e-12,"Non-orthogonal key")
    result[:,:,-1] -= 1.
    return result


def observations(data: dict,n: int) -> dict:
    z,u = data["z"],data["raw"]
    observed = np.diff(z[:,:6],axis=1)
    forecast = data["one_step"]-z[:,:5]
    block = u[:,:25].reshape(len(z),5,10)

    def scale(x):
        return max(np.linalg.norm(x[:n])/np.sqrt(5*n),1.e-10)

    def norm(x,s):
        y = x/s
        return y/np.maximum(1.,np.linalg.norm(y,axis=2,keepdims=True)/3.)

    want = np.repeat((z[:,10]-z[:,5])[:,None]/5.,5,axis=1)
    guess = np.diff(np.concatenate((z[:,5:6],data["context"]),axis=1),axis=1)
    return dict(u=norm(block,scale(block)),v=norm(observed,scale(observed)),p=norm(forecast,scale(forecast)),
                current=norm(u[:,25:].reshape(len(z),5,10),scale(block)),
                expected=norm(guess,scale(forecast)),target=norm(want,scale(observed)))


def features(head: str, x: dict, n: int, mode: str) -> tuple:
    if mode in ("none","absolute"):
        return ()
    u,v,p = x["u"],x["v"],x["p"]
    if head=="policy":
        support = p if mode=="unmeasured" else v
        query = x["target"]
        cols = (u,) if mode in ("unmeasured","no_jepa") else (u,p-v)
    else:
        support,query = u,x["current"]
        if mode!="no_jepa":
            support = np.concatenate((support,p),axis=-1)/np.sqrt(2.)
            query = np.concatenate((query,x["expected"]),axis=-1)/np.sqrt(2.)
        cols = (p if mode=="unmeasured" else v,)
    if mode=="single":
        def recent(a):
            r = np.zeros_like(a)
            r[:,4] = a[:,4]
            return r
        support = recent(support)
        cols = tuple(map(recent,cols))
    h = keys(support,mode)
    q = keys(query,"ring" if mode=="swap" else mode)[:,-1]
    if mode in ("single","latest"):
        h = h[:,-1:]
    g = np.einsum("btd,bsd->bts",h,h)+np.eye(h.shape[1])
    # Explicit per-slot inverse for the five observations, independent of the production solve.
    coefficients = np.einsum("btd,bd,bts->bs",h,q,np.linalg.inv(g))
    return tuple(np.einsum("bt,btd->bd",coefficients,np.cumsum(a,axis=1)[:,-h.shape[1]:]) for a in cols)


def memory(cols: tuple, n: int, fit: tuple) -> np.ndarray:
    return np.column_stack([source.scale(v,s[:n]) for v,s in zip(cols,fit,strict=True)])/np.sqrt(len(cols))


def compare(out: np.ndarray, expected: np.ndarray, label: str) -> float:
    check(out.shape==expected.shape and np.isfinite(out).all(), "Wrong shape "+label)
    delta = float(np.max(abs(out-expected)))
    check(delta<=2.e-8,"Full-prefix check "+label+" "+str(delta))
    return delta


def rebuild(head: str, data: dict, ids: np.ndarray, saved: dict, start: int, limit: float) -> dict:
    n = int((ids<start).sum())
    base,y,cap = source.task_features(data,head,n)
    check(cap is None or abs(limit-cap)<1.e-12,"Changed cap")
    base = np.column_stack(base)/np.sqrt(len(base))
    core = source.covariance(base,base)
    columns = observations(data,n)
    features_by_mode = {k:features(head,columns,n,k) for k in FITS}
    check(saved.keys()==set(FITS+PROBES),"Missing interventions")
    current = data["z"][:,5]
    errors = {k:0. for k in saved}
    for mode,raw in features_by_mode.items():
        extra = memory(raw,n,raw) if raw else np.zeros((len(y),0))
        matrix = core+.1*extra@extra.T
        shifted = head=="f25" and mode!="absolute"
        label = y-current if shifted else y
        center = label[:n].mean(0)
        probes = {}
        if mode=="ring":
            probes = {"off":core}
            for alias,alt in (("reorder","swap"),("reset","single")):
                probes[alias] = core+.1*memory(features_by_mode[alt],n,raw)@extra.T
        initial = None
        for batch in range(start,int(ids.max()+1),4):
            idx = np.flatnonzero((ids>=batch)&(ids<batch+4))
            t = idx[0]
            # A fresh solve on the entire revealed prefix; the fitted block excludes all query episodes.
            beta = solve(matrix[:t,:t]+np.eye(t)*.05,label[:t]-center,assume_a="pos")
            if initial is None:
                initial = beta
            candidates = {mode:matrix[idx,:t]@beta}
            if mode=="ring":
                candidates.update({k:v[idx,:t]@beta for k,v in probes.items()})
                candidates["frozen"] = matrix[idx,:n]@initial
            for k,value in candidates.items():
                prediction = value+center
                if shifted:
                    prediction += current[idx]
                delta = compare(saved[k][idx-n],prediction,k)
                errors[k] = max(errors[k],delta)
    return errors


def inventory(config: dict, book: dict, root: Path, pilot: int) -> dict:
    keys = [f"{v}-s{w}" for v in old.prior.VIEWS for w in TRAIN]
    if pilot:
        keys = keys[:1]
    check(set(keys)==book["cells"].keys() and book["pilot"]==pilot and set(config["methods"])==set(FITS+PROBES)
          and book["chain"][0]==sha(root/"design.json") and len(book["chain"])==(7 if pilot else 29),
          "Incomplete submission chain")
    result = {k:[] for k in keys}
    for j in range(3 if pilot else 14):
        for i,head in enumerate(("policy","f25")):
            path = root/f"group-{j:02}-{head}.json"
            receipt = read(path)
            check(receipt["previous"]==book["chain"][2*j+i] and sha(path)==book["chain"][2*j+i+1]
                  and set(keys)==receipt["cells"].keys(),"Wrong release order")
            for k in keys:
                result[k].append(receipt["cells"][k])
    return result


def check_chain(data: dict, start: int, ids: np.ndarray, logs: list, saved: dict) -> None:
    n = int((ids<start).sum())
    for k,log in enumerate(logs):
        head = ("policy","f25")[k%2]
        begin = start+4*(k//2)
        ix = np.flatnonzero((ids>=begin)&(ids<begin+4))
        check(log["head"]==head and log["start"]==ix[0] and log["rows"]==len(ix)
              and log["ids"]==digest(data["starts"][ix])
              and log["outputs"]=={a:digest(row[ix-n]) for a,row in saved[head].items()},
              "Different predictions or row order")


def summarize(panels: list, head: str) -> dict:
    summary = previous.baseline.aggregate(panels,head)
    rows = [p[head]["rows"] for p in panels]
    loss = {k:np.mean([np.asarray(t[k]["mse"]) for t in rows],axis=0) for k in rows[0]}
    denom = loss["null"] if head=="policy" else np.ones(56)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(14,size=(10000,14))
    norm = denom.reshape(14,4).mean(1)[draws].mean(1)
    contrasts = {}
    for k,mse in loss.items():
        if k=="ring":
            continue
        delta = mse-loss["ring"]
        diff = delta.reshape(14,4).mean(1)
        sample = diff[draws].mean(1)/norm
        contrasts[k] = dict(gain=float(delta.mean()/denom.mean()),
                            interval=np.percentile(sample,[2.5,97.5]).tolist(),
                            batches_positive=int((diff>1.e-13).sum()),episodes_positive=int((delta>1.e-13).sum()))
    summary["contrasts"] = contrasts
    return summary


def audit(args) -> None:
    root,cache = run.paths(args.pilot)
    path = root/"submitted.json"
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    spec = run.design(gpu)
    signature = sha(path)
    check(read(path.with_suffix(".verified.json"))==dict(record=signature) and spec==read(root/"design.json"),
          "Missing two submissions")
    book = read(path)
    logs = inventory(spec,book,root,args.pilot)
    inventory_files,_ = run.prior.earlier.prior.prior.ep.previous.inventory(bool(args.pilot))
    panels,checks,loaded = {},{},{}
    binding = None
    start,end = (68,80) if args.pilot else (80,136)
    for key,records in logs.items():
        view,weight = key.rsplit("-s",1)
        archive = old.prior.load(gpu,view,int(weight),inventory_files)
        data = {k:np.concatenate([archive[s][k] for s in ("support","validation","test") if s in archive])
                for k in ("starts","raw","z","one_step","context")}
        idx = {k:digest(data[k]) for k in ("starts","raw")}
        if binding is None:
            binding = idx
        check(idx==binding,"Crossed episode or action identities")
        ids = data["starts"][:,0].astype(int)
        n = int((ids<start).sum())
        check(data["starts"].tolist()==[[e,j*25] for e in range(end) for j in range((ids==e).sum())]
              and len(ids)==(558 if args.pilot else 909) and (args.pilot or n==558)
              and np.array_equal(np.unique(ids),np.arange(end)), "Incomplete recording")
        for field in ("raw","z","one_step","context"):
            data[field] = data[field].astype(float)
        item = book["cells"][key]
        check(item["support"]==n and item["rows"]==len(ids),"Invalid evaluation prefix")
        arrays = {h:old.prior.fit.retrieve(cache/f"{key}-{h}.npz",s) for h,s in item["files"].items()}
        check_chain(data,start,ids,records,arrays)
        checks[key] = {h:rebuild(h,data,ids,arrays[h],start,item["cap"]) for h in ("policy","f25")}
        if not args.pilot:
            for h in ("policy","f25"):
                ref = read(old.OUT/"submitted.json")["cells"][key][h]["arrays"]
                old_matrix = old.prior.fit.retrieve(old.CACHE/f"{key}-{h}.npz",ref)
                checks[key][h]["legacy_none"] = compare(arrays[h]["absolute"],old_matrix["none"],"old none")
        loaded[key] = data,ids,arrays
        print("Reconstructed both recorded heads",key,flush=True)
    check(sha(path)==signature and spec==run.design(gpu),"Study changed during audit")
    report,verdict = {},{}
    if not args.pilot:
        for key,(data,ids,arrays) in loaded.items():
            panels[key] = {h:previous.score(h,data,ids,key,v) for h,v in arrays.items()}
        for view in ("both",*old.prior.VIEWS):
            cells = [v for k,v in panels.items() if view=="both" or k.startswith(view+"-")]
            report[view] = {h:summarize(cells,h) for h in ("policy","f25")}
        for h in ("policy","f25"):
            both = all(table[h]["contrasts"]["none"]["gain"]>0. for table in report.values())
            contrasts = report["both"][h]["contrasts"]
            ordered = all(contrasts[k]["gain"]>0. for k in
                          ("swap","reorder","latest","single","sum","lag","no_jepa"))
            verdict[h] = dict(two_cameras=both,order=ordered,online=contrasts["frozen"]["gain"]>0.)
        verdict["advance"] = all(verdict[h]["two_cameras"] for h in ("policy","f25"))
    file = root/"scores.json"
    run.save(file,dict(submitted=signature,checks=checks,panels=panels,summary=report,verdict=verdict),
             args.verify)
    if args.verify:
        run.save(file.with_suffix(".verified.json"),dict(record=sha(file)),False)
    print("Verified causal association stream",len(checks),flush=True)


if __name__=="__main__":
    audit(run.prior.options())
