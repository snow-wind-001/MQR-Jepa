"""Check the five-event identity by explicit polynomial terms, then re-fit whole prefixes."""
from __future__ import annotations

from itertools import combinations
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_shadow_ring as prior
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_order_response as run

old,legacy,sha = run.old,prior.legacy,run.sha
FITTED = ("calibration","sum","order","area","time","no_error","permuted","swap")


def polynomial(x: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    """Return the degree-two and degree-four imaginary terms, with common normalization."""
    if x.ndim!=4 or x.shape[1::2]!=(5,3):
        raise ValueError("Five writes required")
    v = x.transpose(1,0,2,3)
    denom = np.prod(np.sqrt(1.+np.sum(x*x,axis=3)),axis=1)[...,None]
    a = sum(np.cross(v[i],v[j]) for j,i in combinations(range(5),2))
    b = np.zeros_like(a)
    for l,k,j,i in combinations(range(5),4):
        x1,x2 = np.cross(v[i],v[j]),np.cross(v[k],v[l])
        b += (np.cross(x1,x2)-x1*(v[k]*v[l]).sum(-1,keepdims=True)
              -x2*(v[i]*v[j]).sum(-1,keepdims=True))
    return (a/denom)[...,:2],(b/denom)[...,:2]


def chart(data: dict, task: str, n: int, b: np.ndarray, y: np.ndarray, perm: np.ndarray) -> tuple:
    direct,_,codes,s,stats = prior.inputs(data,task,b,y,n)
    frames = data["z"][n:,:6]
    u = data["raw"][n:,:25].reshape(-1,5,5,2)/stats["speed"]
    d = np.diff(frames,axis=1)
    e = frames[:,1:]-data["one_step"][n:]
    visual = task=="f25"
    def lift(a):
        if visual:
            return a
        return np.concatenate([np.concatenate((a*(i/12.-1.),a*np.exp(-i/5.)),axis=2)
                               for i in range(25)],axis=1)
    if visual:
        center = frames[:,-1]
        w = np.sqrt((u*u).mean(axis=(2,3)))-1.
        v = np.stack((d/stats["motion"],e/stats["surprise"],np.broadcast_to(w[...,None],d.shape)),-1)
        x = direct[:,:,[0,2]]
    else:
        mean = b.reshape(-1,25,2).mean(1)
        center = np.tile(mean,(1,25))
        norm = np.maximum(1.e-12,np.linalg.norm(d,axis=-1)*np.linalg.norm(e,axis=-1))
        w = np.sum(d*e,axis=-1)/norm
        v = np.stack((np.mean(u,axis=2),u[:,:,4],np.broadcast_to(w[...,None],(len(b),5,2))),-1)
        x = direct[...,1:]
    v = .35*np.tanh(v)
    summed = codes["sum"] if visual else codes["sum"][:,:2,:2]
    joined = np.concatenate((x,lift(summed)),axis=2)
    a,h = polynomial(v)
    w = v.copy()
    w[...,1 if visual else 2] = 0.
    permuted = v[np.arange(len(b))[:,None],perm]
    l = np.einsum("nbac,b->nac",v,np.array([-4.,-2.,0.,2.,4.]))
    total = np.sqrt(1.+np.sum(v*v,axis=3)).prod(axis=1)
    time = .2*np.stack((l[...,1],-l[...,0]),axis=-1)/total[...,None]
    keys = dict(order=a+h,area=a,time=time,swap=sum(polynomial(v[:,[0,2,1,3,4]])),
                no_error=sum(polynomial(w)),permuted=sum(polynomial(permuted)),reverse=-a-h,
                zero=np.zeros_like(a))
    mats = {"calibration":x,"sum":joined}
    mats.update({k:np.concatenate((joined,2.*lift(value)),axis=2) for k,value in keys.items()})
    u0 = (b-center)/s
    power = np.sum(u0**2,axis=1)
    valid = power>1.e-20
    for k,t in mats.items():
        if not visual:
            tmp = t.reshape(len(b),25,2,-1)
            t = (tmp-tmp.mean(1,keepdims=True)).reshape(t.shape)
        t = t-u0[...,None]*(np.einsum("ijk,ij->ik",t,u0)/np.maximum(power[:,None],1.e-20))[:,None]
        t[~valid] = 0.
        mats[k] = t
    size = float(np.linalg.norm(h)/max(np.linalg.norm(a+h),1.e-12))
    return mats,center,s,u0,size


def rotate(b: np.ndarray, x: np.ndarray, v: np.ndarray, s: float) -> np.ndarray:
    """Equivalent trigonometric plane rotation from the half-angle tangent."""
    a = np.linalg.norm(x,axis=1,keepdims=True)
    c = np.linalg.norm(v,axis=1,keepdims=True)
    angle = 2.*np.arctan(np.minimum(.35,c/np.maximum(a,1.e-30))*.5)
    return b+s*((np.cos(angle)-1.)*x+np.sin(angle)*a*v/np.maximum(c,1.e-30))


def rebuild(mats: dict, y: np.ndarray, b: np.ndarray, x: np.ndarray, s: float, ids: np.ndarray) -> dict:
    sizes = np.unique(ids,return_counts=True,return_inverse=True)
    w = 1./(sizes[2][sizes[1]]*y.shape[1])
    outputs = {}
    for first in range(ids[0],ids[-1]+1,4):
        ix = np.flatnonzero((ids>=first)&(ids<first+4))
        for mode in FITTED:
            d = mats[mode]
            v = prior.coeff(d,(y-b)/s,w,ix[0])
            variants = {mode:d}
            if mode=="order":
                variants.update({k:mats[k] for k in ("zero","reverse")})
                variants.update({"same_"+k:mats[k] for k in ("area","time","no_error","permuted","swap")})
            for k,z in variants.items():
                outputs.setdefault(k,[]).append(rotate(b[ix],x[ix],z[ix]@v,s))
    return {"base":b,**{k:np.concatenate(v) for k,v in outputs.items()}}


def cell(task: str, data: dict, key: str, info: dict, logs: list, cache: Path, pilot: int) -> dict:
    filename = key+"-"+task+".npz"
    output = old.prior.fit.retrieve(cache/filename,info["arrays"])
    ids = data["starts"][:,0].astype(int)
    n = int((ids<(68 if pilot else 80)).sum())
    terms,y,_ = legacy.task_features(data,task,n)
    b,_,cost = prior.base_forecasts(ids,terms,y,n,356)
    rng = np.random.default_rng(81073)
    perm = np.stack([rng.permutation(5) for _ in b])
    test = ids[n:]
    for j,entry in enumerate(logs):
        ix = np.flatnonzero(test//4==test[0]//4+j)
        check(entry==dict(start=int(ix[0]+n),rows=len(ix),perm=digest(perm[ix]),
              outputs={k:digest(r[ix]) for k,r in output.items()}),"Different batch inputs or decisions")
    mats,center,s,u,ratio = chart(data,task,n,b,y,perm)
    predictions = rebuild(mats,y[n:],b,u,s,test)
    check(predictions.keys()==output.keys(),"Missing order comparison")
    errors = {k:float(abs(a-output[k]).max()) for k,a in predictions.items()}
    check(max(errors.values())<2.e-8,"Reconstruction error "+str(max(errors.items(),key=lambda kv:kv[1])))
    lengths = np.linalg.norm(output["base"]-center,axis=1)
    deviation = {k:float(abs(np.linalg.norm(r-center,axis=1)-lengths).max()) for k,r in output.items()}
    check(max(deviation.values())<1.e-10,"Radial shrinkage")
    sums = {}
    if task=="policy":
        def net(a):
            return a.reshape(-1,25,2).sum(1)
        sums = {k:float(abs(net(r)-net(output["base"])).max()) for k,r in output.items()}
        check(max(sums.values())<1.e-11,"Changed total action")
    k = 6 if task=="f25" else 11
    row,resident = 8*((k+1)*b.shape[1]+1),8*(6+k*k+k)
    check(info["cost"]==dict(base_limit=cost,persistent_extra=resident,pending_row=row,
                              total_limit=cost+resident+row*128),"Changed memory accounting")
    if pilot:
        return {}
    receipt = read(run.prior.OUT/"submitted.json")["cells"][key][task]["arrays"]
    previous = old.prior.fit.retrieve(run.prior.CACHE/"native"/filename,receipt)
    check(np.array_equal(previous["base"],output["base"]),"Base changed")
    for name in ("wider","online","calibrated","fixed"):
        output["prior_"+name] = previous[name]
    z = data["z"][n:]
    target = z[:,10] if task=="f25" else data["raw"][n:,25:].reshape(-1,50)
    output["null"] = np.zeros_like(target)
    rows = {k:legacy.metrics(value,target,z,test,task) for k,value in output.items()}
    health = {k:legacy.spread(value,target,z,80,136,test,task) for k,value in output.items()}
    changes = {k:int((np.linalg.norm(value-output["order"],axis=1)>1.e-12).sum()) for k,value in output.items()}
    return dict(gap=errors,lengths=deviation,totals=sums,quartic_ratio=ratio,changes=changes,rows=rows,health=health)

def aggregate(items: list, task: str) -> dict:
    names = items[0]["rows"].keys()
    mean = {name:np.mean([v["rows"][name]["mse"] for v in items],axis=0) for name in names}
    denominator = float(mean["null"].mean()) if task=="policy" else 1.
    tests = {k:legacy.compare((v-mean["order"])/denominator) for k,v in mean.items() if k!="order"}
    table = {}
    for k in names:
        row = {key:float(np.mean([v["rows"][k][key] for v in items])) for key in items[0]["rows"][k]}
        row.update({key:float(np.mean([v["health"][k][key] for v in items])) for key in items[0]["health"][k]})
        table[k] = dict(row,error=float(mean[k].mean()/denominator))
    primary,anchor = table["order"],table["base"]
    if task=="f25":
        preserved = all(primary[k]>=anchor[k] for k in ("time","retrieve_change"))
    else:
        preserved = (primary["retrieve"]>=anchor["retrieve"] and primary["first5"]<=anchor["first5"]
                     and abs(primary["total_mse"]-anchor["total_mse"])<1.e-12)
    evidence = {k:tests[k]["gain"]>0 for k in ("base","calibration","sum","zero","permuted",
                "same_permuted","same_swap","reverse","time","prior_wider")}
    return dict(rows=table,contrasts=tests,scale=denominator,results=evidence,
                order=all(evidence.values()) and preserved,content=preserved,
                rotation=tests["area"]["gain"]>0 and tests["same_area"]["gain"]>0)


def audit(pilot: int, verify: bool) -> None:
    root,cache = run.paths(pilot)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    config = run.design(gpu)
    path = root/"submitted.json"
    sig = sha(path)
    if not pilot:
        check(read(path.with_suffix(".verified.json"))==dict(record=sig),"Incomplete repeat")
    book = read(path)
    check(config==read(root/"design.json") and book["pilot"]==pilot
          and book["chain"][0]==sha(root/"design.json") and len(book["chain"])==(4 if pilot else 15),
          "Wrong design")
    groups = []
    for i,expected in enumerate(book["chain"][1:]):
        file = root/f"group-{i:02}.json"
        row = read(file)
        check(sha(file)==expected and row["previous"]==book["chain"][i]
              and row["cells"].keys()==book["cells"].keys()
              and all(set(a)=={"f25","policy"} for a in row["cells"].values()),"Broken batch chain")
        groups.append(row["cells"])
    sources,_ = run.prior.ep.previous.inventory(bool(pilot))
    panels = {}
    for view in old.prior.VIEWS:
        for w in TRAIN:
            label = f"{view}-s{w}"
            archive = old.prior.load(gpu,view,w,sources)
            data = {k:np.concatenate([archive[s][k] for s in ("support","validation","test")
                                      if s in archive]).astype(float)
                    for k in ("starts","raw","z","context","one_step")}
            ids = data["starts"][:,0]
            count = 80 if pilot else 136
            check(len(ids)==(558 if pilot else 909) and np.array_equal(np.unique(ids),np.arange(count))
                  and np.array_equal(data["starts"],[[i,j*25] for i in range(count) for j in range((ids==i).sum())]),
                  "Invalid episode layout")
            panels[label] = {t:cell(t,data,label,book["cells"][label][t],[g[label][t] for g in groups],
                                     cache,pilot) for t in ("f25","policy")}
            print("Rebuilt order panel",label,flush=True)
            if pilot:
                check(len(book["cells"])==1,"Extra pilot data")
                print("Verified order pilot",flush=True)
                return
    check(len(panels)==len(book["cells"])==6 and run.design(gpu)==config and sha(path)==sig,"Incomplete inputs")
    results = {}
    for view in ("both",*old.prior.VIEWS):
        p = [a for k,a in panels.items() if view=="both" or k.startswith(view+"-")]
        results[view] = {t:aggregate([d[t] for d in p],t) for t in ("f25","policy")}
    accepted = {t:all(d[t]["order"] for d in results.values()) for t in ("f25","policy")}
    rotation = {t:accepted[t] and all(d[t]["rotation"] for d in results.values()) for t in accepted}
    out = root/"scores.json"
    run.save(out,dict(submitted=sig,panels=panels,summary=results,order=accepted,rotation=rotation),verify)
    if verify:
        run.save(out.with_suffix(".verified.json"),dict(record=sha(out)),False)
    print("Verified order response",len(panels),flush=True)


if __name__=="__main__":
    args = run.prior.ep.options()
    audit(args.pilot,args.verify)
