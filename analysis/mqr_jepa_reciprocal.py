"""Recompute from full raw prefixes and condition on image space, independently of the online solver."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_recording as legacy
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_reciprocal as run

old, sha = run.old, run.sha
FITS = ("ring","none","last","ema","sum","swap","observed","forecast")
EXTRA = ("off","reorder","frozen")


def rms(x: np.ndarray) -> float:
    return max(1.e-10,float(np.sqrt(np.mean(np.linalg.norm(x,axis=-1)**2))))


def normalize(x: np.ndarray, support: int) -> np.ndarray:
    x = x-x[:support].mean(axis=0)
    x /= rms(x[:support])
    return x/np.maximum(1., np.linalg.norm(x,axis=1,keepdims=True)/3.)


def rotate(error: np.ndarray, command: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Rodrigues formula applied to the last two columns using unit plane generators."""
    count,steps,d = error.shape
    check(steps==5 and command.shape==(count,steps,2) and mode in FITS, "Invalid memory input")
    zeros = np.zeros((count,d,2))
    if mode=="none":
        return zeros,np.zeros(count)
    start = np.tile(np.eye(d+2)[:,-2:],(count,1,1))
    h = start.copy()
    summed = zeros.copy()
    sequence = (0,2,1,3,4) if mode=="swap" else range(5)
    for i in sequence:
        e,u = error[:,i], command[:,i]
        a,b = np.linalg.norm(e,axis=1), np.linalg.norm(u,axis=1)
        c = 1./np.hypot(1.,a*b)
        s = c*a*b
        v = np.pad(e/np.where(a>0,a,1.)[:,None],((0,0),(0,2)))
        w = np.pad(u/np.where(b>0,b,1.)[:,None],((0,0),(d,0)))
        if mode in ("last","sum","ema"):
            element = s[:,None,None]*v[:,:d,None]*w[:,None,d:]
            summed = element + {"last":0., "sum":1., "ema":.5}[mode]*summed
        else:
            def generator(y):
                return (v[:,:,None]*(w[:,None,:]@y) - w[:,:,None]*(v[:,None,:]@y))
            tangent = generator(h)
            h += s[:,None,None]*tangent+(1.-c[:,None,None])*generator(tangent)
    if mode in ("last","sum","ema"):
        return summed,np.zeros(count)
    gram_error = abs(h.transpose(0,2,1)@h-np.eye(2)).max(axis=(1,2))
    check(gram_error.max()<=1.e-12, "Inconsistent two-column rotation")
    return h[:,:-2],gram_error


def features(data: dict, n: int) -> tuple:
    frames = data["z"][:,:6]
    observed, predicted = frames[:,1:], data["one_step"]
    raw = data["raw"]
    past = raw[:,:25]
    current = frames[:,-1]
    x = np.column_stack((np.ones(len(frames)),normalize(current,n),
                         normalize(past[:,-5:].reshape(-1,10),n),normalize(past[:,-1],n)))
    commands = raw[:,25:]
    peak = np.linalg.norm(commands,axis=2).max(axis=1)
    med = np.median(peak[:n])
    cap = max(1.e-10,med+8.8956*np.median(abs(peak[:n]-med)))
    clipped = commands.reshape(-1,50)/np.maximum(peak[:,None]/cap,1.)
    scale_u = rms(clipped[:n])
    change = data["z"][:,10]-current
    scale_y = rms(change[:n])
    motor = past.reshape(-1,5,5,2).sum(axis=2)
    motor = motor/rms(motor[:n])
    all_h, bounds = {}, {}
    for mode in FITS:
        values = {"observed":observed-frames[:,:5],
                  "forecast":predicted-frames[:,:5]}.get(mode,observed-predicted)
        e = values-values[:n].mean((0,1))
        all_h[mode],bounds[mode] = rotate(e/rms(e[:n]),motor,mode)
    return x, clipped/scale_u, change/scale_y, commands.reshape(-1,50)/scale_u, scale_u, scale_y, all_h, bounds


def covariance(residual: np.ndarray) -> np.ndarray:
    dim = residual.shape[1]
    raw = residual.T@residual/len(residual)
    result = (raw+np.eye(dim)*(np.trace(raw)/dim+2.e-6))/2.
    np.linalg.cholesky(result)
    return result


def refit(x: np.ndarray, u: np.ndarray, y: np.ndarray, h: np.ndarray) -> tuple:
    """Eliminate the free coefficients by ridge projection of the original data matrices."""
    z = np.column_stack((x,u))
    f = np.einsum("ndi,ni->nd",h,u.reshape(-1,25,2).sum(axis=1)/5.)
    def ridge(a,b):
        return np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@b)
    a = ridge(x,u)
    beta = ridge(z,f)
    residual = f-z@beta
    alpha = float((residual*y).sum()/(1.+(residual*f).sum()))
    b = ridge(z,y-alpha*f)
    return a,b,alpha,covariance(u-x@a),covariance(y-z@b-alpha*f)


def evaluate(params: tuple, x: np.ndarray, d: np.ndarray, u: np.ndarray, h: np.ndarray) -> tuple:
    """Posterior in D-dimensional observation space. Only the forward path uses logged commands."""
    a,b,alpha,sigma,r = params
    mapping = b[-50:].T+alpha*h@np.tile(np.eye(2)/5.,(1,25))
    prior = x@a
    center = x@b[:-50]
    diff = d-center-(mapping@prior[:,:,None])[...,0]
    cross = mapping@sigma
    posterior = prior+(cross.transpose(0,2,1)@np.linalg.solve(r+cross@mapping.transpose(0,2,1),
                                                              diff[:,:,None]))[...,0]
    image = center+(mapping@u[:,:,None])[...,0]
    return posterior,image,prior


def match(x: np.ndarray, y: np.ndarray, msg: str) -> float:
    check(x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all() and
          np.allclose(x,y,rtol=1.e-8,atol=1.e-8),msg)
    return float(np.max(abs(x-y)))


def rebuild(data: dict, n: int, arrays: dict, logs: list) -> dict:
    x,u,y,cmd,su,sy,hs,bounds = features(data,n)
    ids = data["starts"][:,0].astype(int)
    errors = {task:{k:0. for k in a} for task,a in arrays.items()}
    for task in ("policy","f25"):
        names = set(FITS+EXTRA) | ({"prior"} if task=="policy" else set())
        check(set(arrays[task])==names and all(a.shape==(len(ids)-n,50 if task=="policy" else y.shape[1])
              for a in arrays[task].values()),"Missing comparison")
    check(len(logs)==len(np.unique(ids[n:]//4)),"Incomplete replay")
    gain_error = max_gram = 0.
    for j,(plan,forecast) in enumerate(logs):
        ix = np.flatnonzero(ids//4==ids[n]//4+j)
        l = ix[0]
        rel = ix-n
        for task,row in (("policy",plan),("f25",forecast)):
            expected = dict(head=task, start=int(l), rows=len(ix), ids=digest(data["starts"][ix]),
                            outputs={k:digest(r[rel]) for k,r in arrays[task].items()})
            if task=="policy":
                expected.update(gain=row["gain"],gram=row["gram"])
                check(set(row["gain"])==set(row["gram"])==set(FITS+EXTRA),"Missing state check")
            check(expected==row,"Unbound or changed group")
        for mode in FITS:
            params = refit(x[:l],u[:l],y[:l],hs[mode][:l])
            if mode=="ring" and j==0:
                frozen = params
            variants = {mode:(params,mode)}
            if mode=="ring":
                variants.update(off=(params,"none"),reorder=(params,"swap"),frozen=(frozen,"ring"))
            for key,(model,which) in variants.items():
                gap = abs(model[2]-plan["gain"][key])
                gain_error = max(gain_error,gap)
                err = plan["gram"][key]
                check(gap<=1.e-8 and 0.<=err<=1.e-12,"Invalid gain or orthogonality")
                max_gram = max(max_gram,err,float(bounds[which][ix].max()))
                action,image,prior = evaluate(model,x[ix],y[ix],cmd[ix],hs[which][ix])
                outs = [("policy",key,action*su),("f25",key,data["z"][ix,5]+image*sy)]
                if key=="ring":
                    outs.append(("policy","prior",prior*su))
                for task,k,value in outs:
                    delta = match(value,arrays[task][k][rel],f"Different {task} estimates for {k} at batch {j}")
                    errors[task][k] = max(errors[task][k],delta)
    return dict(gain_error=gain_error,gram_error=max_gram,errors=errors,
                gain=[d[0]["gain"]["ring"] for d in logs])


def components(error: np.ndarray) -> dict:
    """Orthogonal projection of each 25-step command error onto mean and centered parts."""
    steps = error.reshape(-1,25,2)
    center = steps.mean(1,keepdims=True)
    values = dict(constant=np.square(center).mean((1,2)),temporal=np.square(steps-center).mean((1,2)),
                  first=np.square(steps[:,0]).mean(1))
    match(values["constant"]+values["temporal"],np.square(error).mean(1),"Invalid error split")
    return values


def score(task: str, data: dict, ids: np.ndarray, key: str, output: dict) -> dict:
    receipt = read(run.prior.OUT/"submitted.json")["cells"][key][task]["arrays"]
    ref = old.prior.fit.retrieve(run.prior.CACHE/"native"/f"{key}-{task}.npz",receipt)
    z = data["z"][ids>=80]
    target = z[:,10] if task=="f25" else data["raw"][ids>=80,25:].reshape(-1,50)
    test = ids[ids>=80]
    output = dict(output,base=ref["base"],order=ref["order"],null=np.zeros_like(target))
    if task=="f25":
        output["current"] = z[:,5]
    rows = {}
    for k,v in output.items():
        rows[k] = legacy.metrics(v,target,z,test,task)
        if task=="policy":
            for prefix,ref in (("",target),("vs_ring_",output["ring"])):
                for name,errors in components(v-ref).items():
                    rows[k][prefix+name] = [float(errors[test==i].mean()) for i in range(80,136)]
    health = {k:legacy.spread(v,target,z,80,136,test,task) for k,v in output.items()}
    changed = {k:int((np.linalg.norm(v-output["ring"],axis=1)>1.e-12).sum()) for k,v in output.items()}
    return dict(rows=rows,health=health,changed=changed)


def aggregate(panels: list, task: str) -> dict:
    cells = [v[task] for v in panels]
    mean = {k:np.mean([c["rows"][k]["mse"] for c in cells],axis=0) for k in cells[0]["rows"]}
    denom = float(mean["null"].mean()) if task=="policy" else 1.
    test = float(mean["null"][-14:].mean()) if task=="policy" else 1.
    table = {}
    for key,mse in mean.items():
        row = {k:float(np.mean([v["rows"][key][k] for v in cells])) for k in cells[0]["rows"][key]}
        row.update({k:float(np.mean([v["health"][key][k] for v in cells])) for k in cells[0]["health"][key]})
        table[key] = dict(row,error=float(mse.mean()/denom),original14=float(mse[-14:].mean()/test))
    tests = {k:legacy.compare((v-mean["ring"])/denom) for k,v in mean.items() if k!="ring"}
    return dict(rows=table,contrasts=tests,scale=denom,subset_scale=test)


def verdict(results: dict) -> dict:
    def positive(keys):
        return all(t["contrasts"][k]["gain"]>0. for v in results.values() for t in v.values() for k in keys)
    both = positive(("none","off","frozen","sum","last","ema"))
    order = positive(("swap","reorder"))
    innovation = positive(("observed","forecast"))
    separate = positive(("base","order"))
    return dict(shared=both,order=both and order,innovation=both and innovation,
                beats_separate=separate,advance=both and order and innovation and separate)


def audit(pilot: int, verify: bool) -> None:
    root,cache = run.paths(pilot)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    config = run.design(gpu)
    path = root/"submitted.json"
    sig = sha(path)
    if not pilot:
        check(read(path.with_suffix(".verified.json"))==dict(record=sig),"Incomplete repeat")
    book = read(path)
    check(config==read(root/"design.json") and book["pilot"]==pilot and book["chain"][0]==sha(root/"design.json")
          and len(book["chain"])==(7 if pilot else 29), "Wrong design")
    logs = []
    for j in range(3 if pilot else 14):
        pair = []
        for i,task in enumerate(("policy","f25")):
            file = root/f"group-{j:02}-{task}.json"
            row = read(file)
            k = 2*j+i
            check(sha(file)==book["chain"][k+1] and row["previous"]==book["chain"][k]
                  and row["cells"].keys()==book["cells"].keys(), "Broken commitment")
            pair.append(row["cells"])
        logs.append(pair)
    sources,_ = run.prior.prior.ep.previous.inventory(bool(pilot))
    panels = {}
    binding = None
    for view in old.prior.VIEWS:
        for weight in TRAIN:
            key = f"{view}-s{weight}"
            archive = old.prior.load(gpu,view,weight,sources)
            data = {k:np.concatenate([archive[s][k] for s in ("support","validation","test") if s in archive])
                    for k in ("starts","raw","z","one_step")}
            current = {k:digest(data[k]) for k in ("starts","raw")}
            if binding is None:
                binding = current
            check(current==binding,"Window identities or commands differ between views or weights")
            for k in ("raw","z","one_step"):
                data[k] = data[k].astype(float)
            ids = data["starts"][:,0].astype(int)
            count = 80 if pilot else 136
            n = int((ids<(68 if pilot else 80)).sum())
            check(len(ids)==(558 if pilot else 909) and (pilot or n==558)
                  and np.array_equal(np.unique(ids),np.arange(count)) and data["z"].shape==(len(ids),11,192)
                  and np.array_equal(data["starts"],[[i,j*25] for i in range(count) for j in range((ids==i).sum())]),
                  "Invalid episode layout")
            ix = np.flatnonzero(ids[1:]==ids[:-1])
            check(np.array_equal(data["z"][ix,5:],data["z"][ix+1,:6])
                  and np.array_equal(data["raw"][ix,25:],data["raw"][ix+1,:25]),"Different recording clock")
            info = book["cells"][key]
            expected = dict(units=8*(204+3+192+5),statistic=8*639**2,
                            solution=8*(205*50+255*192+1+50**2+192**2),columns_per_window=194*2*8)
            check(info["numerical_bytes"]==expected and info["rows"]==len(ids) and info["support"]==n
                  and set(info["files"])=={"policy","f25"}, "Invalid cost or support")
            arrays = {t:old.prior.fit.retrieve(cache/f"{key}-{t}.npz",r) for t,r in info["files"].items()}
            panels[key] = rebuild(data,n,arrays,[(a[key],b[key]) for a,b in logs])
            print("Rebuilt reciprocal panel",key,flush=True)
            if pilot:
                check(len(book["cells"])==1 and config==run.design(gpu) and sig==sha(path),"Invalid pilot")
                print("Verified reciprocal pilot",flush=True)
                return
            for task,a in arrays.items():
                panels[key][task] = score(task,data,ids,key,a)
    check(len(panels)==len(book["cells"])==6 and run.design(gpu)==config and sha(path)==sig,"Missing panels")
    summary = {}
    for view in ("both",*old.prior.VIEWS):
        cells = [v for k,v in panels.items() if view=="both" or k.startswith(view+"-")]
        summary[view] = {t:aggregate(cells,t) for t in ("policy","f25")}
    file = root/"scores.json"
    run.save(file,dict(submitted=sig,binding=binding,panels=panels,summary=summary,verdict=verdict(summary)),verify)
    if verify:
        run.save(file.with_suffix(".verified.json"),dict(record=sha(file)),False)
    print("Verified reciprocal estimates",len(panels),flush=True)


if __name__=="__main__":
    args = run.prior.prior.ep.options()
    audit(args.pilot,args.verify)
