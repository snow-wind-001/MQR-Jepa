"""Reconstruct transport in the compact event span and refit each full recorded prefix."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve, solve_sylvester

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_reciprocal as baseline
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_transport as run

old,sha = run.old,run.sha
FITS = ("ring","none","last","swap","sum","persistence")
MODES = (*FITS,"separate","none_separate","off","reorder","frozen","prior")


def exponential(generator: np.ndarray) -> np.ndarray:
    """Compute a real skew exponential from the complex Hermitian eigendecomposition."""
    w,basis = np.linalg.eigh(1j*generator)
    q = (basis*np.exp(-1j*w)[...,None,:])@basis.conj().swapaxes(-1,-2)
    check(np.max(abs(q.imag))<1.e-10,"Nonreal rotation")
    return q.real


def matrices(p: np.ndarray, v: np.ndarray) -> tuple:
    """Work on a joint span of dimension at most ten. Do not reuse the rank-two update."""
    check(p.shape==v.shape and p.ndim==3 and p.shape[1]==5,"Bad ordered inputs")
    span,r = np.linalg.qr(np.concatenate((p,v),axis=1).transpose(0,2,1))
    left,right = r[:,:,:5],r[:,:,5:]
    results = {}
    for k,a in (("ring",left),("persistence", np.concatenate((0.*right[:,:,:1],right[:,:,:4]),axis=2))):
        outer = np.einsum("nti,nsi->nits",right,a)
        s = outer-outer.swapaxes(-1,-2)
        area = np.linalg.norm(s,axis=(-1,-2))/np.sqrt(2.)
        logs = s*np.divide(np.arctan(area),area,out=np.ones_like(area),where=area>0.)[:,:,None,None]
        step = exponential(logs)
        results[k] = step[:,4]@step[:,3]@step[:,2]@step[:,1]@step[:,0]
        if k=="ring":
            results["none"] = np.broadcast_to(np.eye(r.shape[1]),results[k].shape)
            results["last"] = step[:,4]
            results["sum"] = exponential(logs.sum(1))
            results["swap"] = step[:,4]@step[:,3]@step[:,1]@step[:,2]@step[:,0]
            results["reverse"] = step[:,0]@step[:,1]@step[:,2]@step[:,3]@step[:,4]
    gram = max(float(abs(q@q.transpose(0,2,1)-results["none"]).max()) for q in results.values())
    check(gram<1.e-10,"Orthogonality or orientation error")
    return span,results,gram


def transform(span: np.ndarray, maps: np.ndarray, x: np.ndarray, inverse: bool) -> np.ndarray:
    """Apply only within the small span. The orthogonal complement is invariant."""
    projection = np.einsum("ndi,nd->ni",span,x)
    mapped = np.einsum("nji,nj->ni" if inverse else "nij,nj->ni",maps,projection)
    return x+np.einsum("ndi,ni->nd",span,mapped-projection)


def inputs(data: dict, n: int) -> tuple:
    frames = data["z"][:,:6]
    past = data["raw"][:,:25]
    current = frames[:,-1]
    v = np.diff(frames,axis=1)
    p = data["one_step"]-frames[:,:5]
    x = np.column_stack((np.ones(len(v)),*(baseline.normalize(t,n) for t in
                          (current,past[:,20:].reshape(-1,10),past[:,-1],v[:,-1]))))
    motion = data["z"][:,10]-current
    actions = data["raw"][:,25:]
    peak = np.linalg.norm(actions,axis=2).max(1)
    m = np.median(peak[:n])
    cap = max(1.e-10,m+6.*1.4826*np.median(abs(peak[:n]-m)))
    clipped = actions.reshape(-1,50)/np.maximum(1.,peak[:,None]/cap)
    su,sy = baseline.rms(clipped[:n]),baseline.rms(motion[:n])
    sp,sv = baseline.rms(p[:n]),baseline.rms(v[:n])
    span,maps,err = matrices(p/sp,v/sv)
    aligned = {k:transform(span,r,motion/sy,True) for k,r in maps.items()}
    d = np.linalg.norm(v[n:],axis=2)/np.maximum(1.e-10,np.linalg.norm(p[n:],axis=2))
    info = dict(ratio=np.quantile(d,[.1,.5,.9]).tolist(),cap=cap,gram=err,scales=[su,sy,sp,sv],
                rotation=float(np.linalg.norm(maps["ring"][n:]-maps["none"][n:],axis=(1,2)).mean()),
                change={k:float(np.linalg.norm(b[n:]-aligned["ring"][n:])/max(1.e-10,np.linalg.norm(b[n:])))
                        for k,b in aligned.items()})
    return x,clipped/su,actions.reshape(-1,50)/su,aligned,span,maps,current,info


def solve_prefix(x: np.ndarray, u: np.ndarray, y: np.ndarray) -> tuple:
    """Explicit residuals on the entire prefix. Solve in Schur form, not by spectral division."""
    labels = np.column_stack((u,y))
    mean = solve(x.T@x+np.eye(x.shape[1]),x.T@labels,assume_a="pos")
    left,right = np.split(labels-x@mean,[50],axis=1)
    a,b,c = left.T@left+np.eye(50),right.T@right+np.eye(y.shape[1]),left.T@right
    w = solve_sylvester(a,b,2.*c)
    error = np.linalg.norm(a@w+w@b-2.*c)/(1.+np.linalg.norm(c))
    s = np.linalg.svd(w,compute_uv=False)
    check(s[0] < 1.+1.e-10 and error<1.e-9,"Unverified shared response")
    z = w.reshape(25,2,-1)
    fraction = np.linalg.norm(z-z.mean(0))/max(1.e-10,np.linalg.norm(z))
    separate = (mean, solve(a,c,assume_a="pos"),solve(b,c.T,assume_a="pos"))
    return (mean,w,w.T), separate, dict(norm=float(s[0]),defect=float(error),centered=float(fraction))


def rebuild(data: dict, n: int, arrays: dict, logs: list) -> dict:
    ids = data["starts"][:,0].astype(int)
    x,u,actual,aligned,span,maps,current,info = inputs(data,n)
    su,sy = info["scales"][:2]
    total = len(ids)-n
    check(x.shape==(n+total,397) and current.shape==(n+total,192) and total>0,"Wrong geometry")
    errors = {task:{k:0. for k in a} for task,a in arrays.items()}
    for task,field in arrays.items():
        check(set(field)==set(MODES) and all(a.shape==(total,50 if task=="policy" else 192)
              for a in field.values()),"Missing interventions")
    check(len(logs)==len(np.unique(ids[n:]//4)),"Incomplete schedule")
    estimates = []
    for j,(plan,forecast) in enumerate(logs):
        ix = np.flatnonzero(ids//4==ids[n]//4+j)
        k = ix[0]
        check(k>=n and np.array_equal(ix,np.arange(k,k+len(ix))),"Noncausal prefix")
        rel = ix-n
        for task,row in (("policy",plan),("f25",forecast)):
            expected = dict(head=task,start=int(k),rows=len(ix),ids=digest(data["starts"][ix]),
                            outputs={m:digest(a[rel]) for m,a in arrays[task].items()})
            check(expected==row,"Changed recording submission")
        stats = {}
        for mode in FITS:
            head,free,stats[mode] = solve_prefix(x[:k],u[:k],aligned[mode][:k])
            variants = {mode:(head,mode)}
            if mode=="ring":
                if j==0:
                    frozen = head
                variants.update(separate=(free,mode),off=(head,"none"),reorder=(head,"swap"),
                                frozen=(frozen,mode),prior=(head,mode))
                seq = actual[ix].reshape(-1,25,2)
                centered = (seq-seq.mean(1,keepdims=True)).reshape(-1,50)
                stats[mode]["temporal_output"] = float(baseline.rms(centered@head[1])*sy)
                stats[mode]["input_output"] = float(baseline.rms(actual[ix]@head[1])*sy)
            elif mode=="none":
                variants["none_separate"] = (free,mode)
            for key,((mean,f,b),frame) in variants.items():
                ma,mb = np.split(x[ix]@mean,[50],axis=1)
                act = ma if key=="prior" else ma+(aligned[frame][ix]-mb)@b
                code = mb if key=="prior" else mb+(actual[ix]-ma)@f
                z = current[ix]+sy*transform(span[ix],maps[frame][ix],code,False)
                for task,value in (("policy",su*act),("f25",z)):
                    error = baseline.match(arrays[task][key][rel],value,"Different full-prefix "+task+" "+key)
                    errors[task][key] = max(errors[task][key],error)
        estimates.append(stats)
    return dict(errors=errors,estimates=estimates,geometry=info)


def score(task: str, data: dict, ids: np.ndarray, key: str, result: dict) -> dict:
    path = run.earlier.OUT/"submitted.json"
    signs = read(path)["cells"][key]["files"][task]
    former = old.prior.fit.retrieve(run.earlier.CACHE/"native"/f"{key}-{task}.npz",signs)
    table = baseline.score(task,data,ids,key,dict(result,twocolumn=former["ring"]))
    if task=="policy":
        target = data["raw"][ids>=80,25:].reshape(-1,50)
        for name,value in table["rows"].items():
            if name in result or name=="twocolumn":
                prediction = former["ring"] if name=="twocolumn" else result[name]
                errors = np.square(target[:,:10]-prediction[:,:10]).mean(1)
                value["first5"] = [float(errors[ids[ids>=80]==i].mean()) for i in range(80,136)]
    return table


def verdict(summary: dict) -> dict:
    def positive(keys):
        return all(t["contrasts"][k]["gain"]>0. for v in summary.values() for t in v.values() for k in keys)
    both = positive(("none","off","frozen","sum","last","twocolumn"))
    order = positive(("swap","reorder"))
    jepa = positive(("persistence",))
    separate = positive(("separate","none_separate","base","order"))
    return dict(shared=both,order=both and order,prediction=both and jepa,
                beats_separate=separate,advance=both and order and jepa and separate)


def audit(pilot: int, verify: bool) -> None:
    root,cache = run.paths(pilot)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    config = run.design(gpu)
    path = root/"submitted.json"
    sig = sha(path)
    check(read(path.with_suffix(".verified.json"))==dict(record=sig),"Incomplete repeat")
    book = read(path)
    check(config==read(root/"design.json") and tuple(config["modes"])==MODES and book["pilot"]==pilot
          and book["chain"][0]==sha(root/"design.json") and len(book["chain"])==(7 if pilot else 29),
          "Wrong recording design")
    logs = []
    for j in range(3 if pilot else 14):
        pair = []
        for i,task in enumerate(("policy","f25")):
            file = root/f"group-{j:02}-{task}.json"
            row = read(file)
            k = 2*j+i
            check(sha(file)==book["chain"][k+1] and row["previous"]==book["chain"][k]
                  and row["cells"].keys()==book["cells"].keys(),"Broken submission chain")
            pair.append(row["cells"])
        logs.append(pair)
    sources,_ = run.earlier.prior.prior.ep.previous.inventory(bool(pilot))
    panels, prepared = {}, {}
    binding = None
    keys = [f"{view}-s{w}" for view in old.prior.VIEWS for w in TRAIN]
    if pilot:
        keys = keys[:1]
    check(set(book["cells"])==set(keys),"Unexpected camera or weights")
    for key in keys:
        view,w = key.rsplit("-s",1)
        archive = old.prior.load(gpu,view,int(w),sources)
        data = {k:np.concatenate([archive[s][k] for s in ("support","validation","test") if s in archive])
                for k in ("starts","raw","z","one_step")}
        current = {k:digest(data[k]) for k in ("starts","raw")}
        if binding is None:
            binding = current
        check(current==binding,"Windows or commands differ across views")
        for k in ("raw","z","one_step"):
            data[k] = data[k].astype(float)
        ids = data["starts"][:,0].astype(int)
        count = 80 if pilot else 136
        n = int((ids<(68 if pilot else 80)).sum())
        check(len(ids)==(558 if pilot else 909) and (pilot or n==558) and
              np.array_equal(np.unique(ids),np.arange(count)) and data["z"].shape==(len(ids),11,192)
              and np.array_equal(data["starts"],[[i,j*25] for i in range(count) for j in range((ids==i).sum())]),
              "Wrong episode layout")
        ix = np.flatnonzero(ids[1:]==ids[:-1])
        check(np.array_equal(data["z"][ix,5:],data["z"][ix+1,:6]) and
              np.array_equal(data["raw"][ix,25:],data["raw"][ix+1,:25]),"Broken chronology")
        info = book["cells"][key]
        expected = dict(support_scales=8*(396+4+5),gram=8*639**2,coefficients=8*(397*242+50*192),
                        event_bytes_per_row=8*10*192)
        check(info["numerical_bytes"]==expected and info["rows"]==len(ids) and info["support"]==n
              and set(info["files"])=={"policy","f25"},"Invalid memory or support")
        arrays = {t:old.prior.fit.retrieve(cache/f"{key}-{t}.npz",r) for t,r in info["files"].items()}
        panels[key] = rebuild(data,n,arrays,[(a[key],b[key]) for a,b in logs])
        prepared[key] = data,ids,arrays
        print("Rebuilt full-prefix response", key, flush=True)
    check(run.design(gpu)==config and sha(path)==sig,"Changed after submission")
    summary = {}
    if not pilot:
        for key,(data,ids,arrays) in prepared.items():
            for task,values in arrays.items():
                panels[key][task] = score(task,data,ids,key,values)
        for view in ("both",*old.prior.VIEWS):
            cells = [v for k,v in panels.items() if view=="both" or k.startswith(view+"-")]
            summary[view] = {t:baseline.aggregate(cells,t) for t in ("policy","f25")}
    file = root/"scores.json"
    run.save(file,dict(submitted=sig,binding=binding,panels=panels,summary=summary,
                       verdict=verdict(summary) if not pilot else None),verify)
    if verify:
        run.save(file.with_suffix(".verified.json"),dict(record=sha(file)),False)
    print("Verified transport estimates",len(panels),flush=True)


if __name__=="__main__":
    args = run.options()
    audit(args.pilot,args.verify)
