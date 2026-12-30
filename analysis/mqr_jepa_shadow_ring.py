"""Rebuild shadow admissions and full-prefix regressions in NumPy without the online class."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_episode_history as ep
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_shadow_ring as run

old, sha, legacy = ep.old, ep.sha, ep.legacy
DIRECTIONS = ("swap","reset","no_error","sum","fast")
PAIRED = tuple("paired_"+k for k in (*DIRECTIONS,"shuffle"))
MODELS = ("growth","fixed",*DIRECTIONS,"sham",*PAIRED)


def base_forecasts(ids: np.ndarray, terms: list, y: np.ndarray, n: int, width: int) -> tuple:
    """Recompute fixed coordinates, then refit to the entire revealed prefix."""
    x = np.column_stack(terms)/np.sqrt(len(terms))
    anchors = np.random.default_rng(49031).permutation(n)[:width]
    z = ep.bounded.mapping({"online":x},anchors)["online"]
    center = y[:n].mean(0)
    online,frozen = [],[]
    for first in range(int(ids[n]),int(ids[-1])+1,4):
        ix = np.flatnonzero((ids>=first)&(ids<first+4))
        end = ix[0]
        a = z[:end]
        value = solve(a.T@a+.05*np.eye(width),a.T@(y[:end]-center),assume_a="pos")
        if end==n:
            initial = value
        online.append(z[ix]@value+center)
        frozen.append(z[ix]@initial+center)
    cost = ep.expense(width,x.shape[1],y.shape[1],8*(x.shape[1]+len(terms)),0,y.shape[1]==50)[1]
    return np.concatenate(online),np.concatenate(frozen),cost


def memory(events: np.ndarray, task: str, mode: str) -> np.ndarray:
    """An independent real matrix product, without the online quaternion implementation."""
    v = events.copy()
    if mode=="no_error":
        v[..., 2 if task=="policy" else 1] = 0.
    if mode=="swap":
        v[:, [1,2]] = v[:, [2,1]]
    if mode=="reset":
        v = v[:, -1:]
    if mode=="fast":
        v *= np.exp2(np.arange(-4,1))[None,:,None,None]
    if mode in ("ema","sum"):
        h = np.zeros_like(v[:,0])
        for event in np.swapaxes(v,0,1):
            h = h*(.5 if mode=="ema" else 1.)+event
        v = h[:,None]
    q = np.zeros((*v.shape[::2],4))
    q[...,0] = 1.
    for event in np.swapaxes(v,0,1):
        q = ep.rotation(q,event)
    xy = q[...,1:3]
    if task=="f25":
        return xy
    return np.concatenate([np.concatenate((xy,np.exp(-t/5.)*xy),axis=-1) for t in range(25)],axis=1)


def inputs(data: dict, task: str, base: np.ndarray, y: np.ndarray, n: int) -> tuple:
    frames = data["z"][:,:6]
    motion = np.diff(frames,axis=1)
    err = frames[:,1:]-data["one_step"]
    u = data["raw"][:,:25]
    def rms(a):
        return max(float(np.sqrt(np.mean(a[:n]**2))),1.e-9)
    disp = frames[:,-1]-frames[:,0]
    scales = dict(motion=rms(motion),surprise=rms(err),speed=rms(u),displacement=rms(disp))
    steps = u[n:].reshape(-1,5,5,2)/scales["speed"]
    diff,residual = motion[n:],err[n:]
    if task=="f25":
        s = scales["displacement"]
        z = frames[n:,-1]
        x = np.stack((base-y[:n].mean(0),z-base,data["context"][n:,4]-z),axis=2)/s
        proxy = disp[n:]/s
        speed = np.linalg.norm(steps,axis=(2,3))/np.sqrt(10.)-1.
        v = np.stack((diff/scales["motion"],residual/scales["surprise"],
                      np.broadcast_to(speed[...,None],diff.shape)),axis=-1)
    else:
        s = scales["speed"]
        t = np.arange(25)[None,:,None]
        q = np.exp(-t/5.)
        recent = steps.mean(2)
        b = base.reshape(-1,25,2)/s
        x = np.stack((b,b*(t/12.-1.),steps[:,-1,-1:]*q,recent[:,-1:]*q),axis=3).reshape(-1,50,4)
        proxy = (recent.mean(1,keepdims=True)*q).reshape(-1,50)
        denom = np.linalg.norm(diff,axis=2)*np.linalg.norm(residual,axis=2)
        angle = (diff*residual).sum(2)/np.maximum(denom,1.e-12)
        v = np.stack((recent,steps[:,:,-1],np.repeat(angle[...,None],2,axis=2)),axis=-1)
    codes = {k:memory(.35*np.tanh(v),task,k) for k in ("ring","ema",*DIRECTIONS)}
    return x,proxy,codes,s,scales


def coeff(x: np.ndarray, residuals: np.ndarray, w: np.ndarray, end: int) -> np.ndarray:
    """Stack all eligible rows and perform a direct dense solve with fixed ridge one."""
    design = x[:end].reshape(-1,x.shape[2])
    scale = np.repeat(np.sqrt(w[:end]),x.shape[1])
    a = design*scale[:,None]
    b = residuals[:end].ravel()*scale
    return np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@b)


def replay(name: str, ids: np.ndarray, base: np.ndarray, x: np.ndarray, proxy: np.ndarray,
           codes: dict, y: np.ndarray, scale: float, batches: list) -> tuple:
    """Determine birth, fit and eligibility anew, without consulting recorded decisions."""
    born = None if name=="growth" or name in PAIRED else 0
    d,p = x.shape[1:]
    mode = name.removeprefix("paired_")
    code = codes[mode if mode in DIRECTIONS else "ring"]
    counts = np.unique(ids,return_inverse=True,return_counts=True)
    weight = 1./(counts[2][counts[1]]*d)
    residuals = (y-base)/scale
    output,errors,align,history = {},[],[],[]
    enable = False
    for step,log in enumerate(batches):
        rows = np.flatnonzero(ids//4==int(ids[0])//4+step)
        end = rows[0]
        started = born is not None
        trained = started and step>born
        active = enable
        a = coeff(x,residuals,weight,end)
        value = base[rows]+scale*(x[rows]@a)
        this = dict(base=base[rows],calibrated=value,ring=value,ema=value,zero=value)
        if name=="sham":
            shift = int(np.unique(ids[rows],return_counts=True)[1].max())
            new = np.roll(rows,shift)
            check(np.all(ids[new]!=ids[rows]),"Unshuffled target")
            residuals[rows] = (y[new]-base[rows])/scale
        if trained:
            for tag,h in (("ring",code),("ema",codes["ema"])):
                extra = h.copy()
                extra[ids<ids[0]+4*born] = 0.
                if name=="paired_shuffle":
                    for j in range(born,step):
                        part = np.flatnonzero(ids//4==int(ids[0])//4+j)
                        order = np.roll(part,np.unique(ids[part],return_counts=True)[1].max())
                        check(np.all(ids[part]!=ids[order]),"Expected memory from other episodes")
                        extra[part] = h[order]
                features = np.concatenate((x,extra),axis=2)
                c = coeff(features,residuals,weight,end)
                this[tag] = base[rows]+scale*(features[rows]@c)
                if tag=="ring":
                    co = c
                    this["zero"] = base[rows]+scale*(x[rows]@c[:p])
        this["online"] = this["ring"] if active else base[rows]
        this["mask"] = this["zero"] if active else base[rows]
        this["remove"] = this["calibrated"] if active else base[rows]
        if name=="growth":
            for mode in DIRECTIONS:
                f = np.concatenate((x[rows],codes[mode][rows]),axis=2)
                estimate = base[rows]+scale*(f@co) if trained else this["ring"]
                this["trial_"+mode] = estimate
                this["live_"+mode] = estimate if active else base[rows]
        for key,v in this.items():
            output.setdefault(key,[]).append(v)
        u = (residuals[rows]-x[rows]@a)*np.sqrt(weight[rows,None])
        v = proxy[rows]*np.sqrt(weight[rows,None])
        similarity = float((u*v).sum()/max(1.e-18,np.linalg.norm(u)*np.linalg.norm(v)))
        align.append(similarity)
        m = code.shape[-1]
        check(log["states"][name]==dict(enabled=active,born=born,
              pending=8*len(rows)*(1+d*(p+2+(2*m if started else 0)))), "Changed admission or bytes")
        if trained:
            target = residuals[rows]*scale+base[rows]
            def loss(k):
                return float((((target-this[k])/scale)**2*weight[rows,None]).sum())
            vals = np.array([loss(k) for k in ("base","calibrated","ema")])
            history.append((vals-loss("ring"))/np.maximum(1.e-18,vals))
            r = np.stack(history[-3:])
            enable = bool((r.mean(0)>.001).all() and ((r>0).sum(0)>=2).all())
        if not started and step>0 and abs(align[-2])>.03 and abs(align[-1])>.03 and align[-1]*align[-2]>0:
            born = step+1
        audit = log["feedback"][name]
        check(audit["born"]==born and audit["enabled_next"]==enable and
              audit["trained"]==(step+1-born if started else 0) and
              (audit["gains"] is not None)==trained, "Changed state transition")
        errors.append(abs(audit["alignment"]-similarity))
        if trained:
            errors.append(abs(history[-1]-audit["gains"]).max())
    check(max(errors)<1.e-7, "Incorrect forward-only gain estimates")
    return {k:np.concatenate(v) for k,v in output.items()},float(max(errors))

def verify(data: dict, task: str, start: int, log: dict, output: dict) -> tuple:
    all_ids = data["starts"][:,0].astype(int)
    n = int((all_ids<start).sum())
    ids = all_ids[n:]
    batches = log["batches"]
    terms,y,cap = legacy.task_features(data,task,n)
    check(log["cap"]==cap or (cap is not None and abs(log["cap"]-cap)<1.e-12), "Wrong policy clipping")
    d = y.shape[1]
    width = 449 if task=="f25" else 395
    base,frozen,base_cost = base_forecasts(all_ids,terms,y,n,356)
    wider,_,wide_cost = base_forecasts(all_ids,terms,y,n,width)
    x,proxy,codes,s,scales = inputs(data,task,base,y,n)
    check(all(abs(v-log["scales"][k])<1.e-10 for k,v in scales.items()), "Wrong support scales")
    p,m = x.shape[2],codes["ring"].shape[2]
    capacity = 5957144 if task=="f25" else 4933784
    resident = 8*(19+p*(p+1)+2*(p+m)*(p+m+1))
    boundary = base_cost+resident+8*128*(1+d*(2+p+2*m))
    nxt = wide_cost+8*(4*width+2+sum(k.shape[1] for k in terms)+d+128)
    check(boundary==capacity and wide_cost<=capacity<nxt and
          log["costs"]==dict(base=base_cost,wider=wide_cost), "Wrong memory budgets")
    check(len(batches)*4==len(np.unique(ids)), "Changed group count")
    enabled,starts,peaks = [],[],[]
    for j,block in enumerate(batches):
        loc = np.flatnonzero(ids//4==ids[0]//4+j)
        check(block["start"]==int(loc[0])+n and block["step"]==j and block["n"]==len(loc)
              and np.array_equal(np.unique(ids[loc]),np.arange(start+4*j,start+4*j+4))
              and set(block["feedback"])==set(block["states"])==set(MODELS)
              and block["commitments"]=={k:digest(v[loc]) for k,v in output.items()},
              "Unsealed or interleaved prediction")
        state = block["states"]["growth"]
        check(all(block["states"][k]["born"]==state["born"] for k in PAIRED),"Misaligned birth")
        enabled.extend([state["enabled"]]*len(loc))
        starts.append(state["enabled"])
        extra = resident if state["born"] is not None else 8*(19+p*(p+1))
        peaks.append(base_cost-8*128*356+extra+8*len(loc)*356+state["pending"])
    mask = np.asarray(enabled,bool)
    expected = dict(wider=wider,frozen=frozen)
    gaps = {}
    for k in MODELS:
        vals,gaps[k] = replay(k,ids,base,x,proxy,codes,y[n:],s,batches)
        if k=="growth":
            expected.update(vals)
            expected["paired_ema"] = np.where(mask[:,None],vals["ema"],base)
        elif k in PAIRED:
            expected[k] = np.where(mask[:,None],vals["ring"],base)
            expected["trial_"+k] = vals["ring"]
        else:
            expected[k] = vals["ring"]
            if k=="fixed":
                expected.update(fixed_gated=vals["online"],fixed_ema=vals["ema"],
                                paired_fixed=np.where(mask[:,None],vals["ring"],base))
    check(expected.keys()==output.keys(),"Missing comparison")
    err = {k:float(abs(v-output[k]).max()) for k,v in expected.items()}
    check(max(err.values())<2.e-8, "Residual reconstruction "+str(sorted(err.items(),key=lambda kv:-kv[1])[:2]))
    for name in ("online","mask","remove","paired_ema","paired_fixed",*PAIRED):
        check(np.array_equal(output[name][~mask],output["base"][~mask]),"Inactive correction")
    check(not any(starts[:5]),"Early activation")
    final = batches[-1]["feedback"]["growth"]
    stats = dict(allocated_from=final["born"],active=starts,
                 enabled_episodes=4*sum(starts),enabled_rows=int(mask.sum()),
                 enabled_next=final["enabled_next"],trained=final["trained"],
                 reversals=sum(int(a and not b) for a,b in zip(starts,starts[1:])),
                 resumption=sum(int(not a and b) for a,b in zip(starts,starts[1:]))-int(any(starts)),
                 changed={k:int(np.any(np.abs(output["online"]-output[k])>1.e-12,axis=1).sum())
                          for k in ("base","mask","remove","paired_shuffle","live_swap","paired_ema")},
                 resident_if_allocated=base_cost-8*128*356+resident,extra_resident=resident,
                 peak=max(peaks),max_allowed=capacity,wider_max=wide_cost,wider_next=nxt,
                 wider_resident=wide_cost-8*128*width,
                 wider_peak=wide_cost-8*width*(128-max(a["n"] for a in batches)))
    return dict(errors=err,gates=gaps,statistics=stats),ids,n


def panel(label: str, parts: dict, recorded: dict, cache: Path, pilot: int) -> dict:
    data = {k:np.concatenate([parts[group][k] for group in ("support","validation","test")
                              if group in parts]).astype(float) for k in ("z","one_step","raw","context","starts")}
    start,end = (68,80) if pilot else (80,136)
    addresses = data["starts"]
    ids = addresses[:,0].astype(int)
    earlier = np.flatnonzero(addresses[:,1]>0)-1
    expect = [[i,j*25] for i in range(end) for j in range(int((ids==i).sum()))]
    check(np.array_equal(addresses,expect) and np.array_equal(data["z"][earlier,5:],data["z"][earlier+1,:6])
          and np.array_equal(data["raw"][earlier,25:],data["raw"][earlier+1,:25])
          and np.array_equal(np.unique(ids),np.arange(end)) and len(ids)==(558 if pilot else 909),
          "Discontinuous or missing recording")
    result = {}
    check(set(recorded)=={"f25","policy"}, "Missing task")
    for task,log in recorded.items():
        fname = f"{label}-{task}.npz"
        output = old.prior.fit.retrieve(cache/fname,log["arrays"])
        validation,labels,n = verify(data,task,start,log,output)
        if not pilot:
            check(n==558,"Wrong support boundary")
            prior = run.ep
            receipts = read(prior.OUT/"submitted.json")["cells"][label][task]["arrays"]
            history = old.prior.fit.retrieve(prior.CACHE/"native"/fname,receipts)
            check(np.array_equal(history["wide"],output["base"]) and
                  np.array_equal(history["wide_fixed"],output["frozen"]),"Wrong reference prediction")
            z = data["z"][n:]
            target = z[:,10] if task=="f25" else data["raw"][n:,25:].reshape(-1,50)
            output.update(zero=np.zeros_like(target),slow=history["carry"],fast256=history["fast"])
            rows = {k:legacy.metrics(v,target,z,labels,task) for k,v in output.items()}
            health = {k:legacy.spread(v,target,z,80,136,labels,task) for k,v in output.items()}
            result[task] = dict(**validation,rows=rows,content=health)
        print("Rebuilt shadow decision",label,task,flush=True)
    return result


def aggregate(cells: list, task: str) -> dict:
    """Fixed stream, common four-episode resampling. Enabled-only subsets are descriptive."""
    names = cells[0]["rows"].keys()
    losses = {k:np.array([v["rows"][k]["mse"] for v in cells]) for k in names}
    scale = float(losses["zero"].mean()) if task=="policy" else 1.
    mean = {k:np.mean(v,axis=0)/scale for k,v in losses.items()}
    by = {k:legacy.compare(m-mean["online"]) for k,m in mean.items() if k!="online"}
    active = np.repeat([v["statistics"]["active"] for v in cells],4,axis=1)
    held = int(active.sum())
    seen = sum(v["statistics"]["allocated_from"] is not None for v in cells)
    all_rows = {}
    for k in names:
        row = {field:float(np.mean([v["rows"][k][field] for v in cells])) for field in cells[0]["rows"][k]}
        row.update({field:float(np.mean([v["content"][k][field] for v in cells]))
                    for field in cells[0]["content"][k]})
        row["relative"] = float(mean[k].mean())
        row["enabled_only"] = float(losses[k][active].mean()/scale) if held else None
        all_rows[k] = row
    tests = ("base","calibrated","mask","remove","wider","paired_ema","live_swap","live_reset",
             "live_no_error",*PAIRED)
    gains = {k:by[k]["gain"]>0 for k in tests}
    timing = ("fixed","fixed_gated","paired_fixed")
    return dict(rows=all_rows,gain=by,allocated=seen,enabled_cell_episodes=held,checks=gains,
                better=all(gains.values()),growth_better=all(by[k]["gain"]>0 for k in timing),
                denominator=scale)


def audit(pilot: int, verify_only: bool) -> None:
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    root,cache = run.paths(pilot)
    spec = run.design(gpu)
    path = root/"submitted.json"
    signature = sha(path)
    if not pilot:
        check(read(path.with_suffix(".verified.json"))==dict(record=signature), "Require repeated submission")
    entry = read(path)
    anchor = sha(root/"design.json")
    check(spec==read(root/"design.json") and entry["design"]==anchor and entry["pilot"]==pilot
          and len(entry["chain"])==(3 if pilot else 14), "Invalid receipt")
    cells = entry["cells"]
    for j,value in enumerate(entry["chain"]):
        f = root/f"batch-{j:02}.json"
        records = {label:{task:{k:v for k,v in d["batches"][j].items() if k!="feedback"}
                          for task,d in row.items()} for label,row in cells.items()}
        check(value==sha(f) and read(f)==dict(previous=anchor,step=j,cells=records), "Unsealed group")
        anchor = value
    archive,_ = run.ep.previous.inventory(bool(pilot))
    details = {}
    for view in old.prior.VIEWS:
        for w in TRAIN:
            name = f"{view}-s{w}"
            parts = old.prior.load(gpu,view,w,archive)
            details[name] = panel(name,parts,cells[name],cache,pilot)
            if pilot:
                check(set(cells)=={name}, "Unexpected pilot cells")
                print("Verified shadow pilot",name,flush=True)
                return
    check(details.keys()==cells.keys() and len(details)==6 and run.design(gpu)==spec and sha(path)==signature,
          "Incomplete shadow study")
    result = {}
    for view in ("both",*old.prior.VIEWS):
        rows = [a for k,a in details.items() if view=="both" or k.startswith(view+"-")]
        result[view] = {t:aggregate([z[t] for z in rows],t) for t in ("f25","policy")}
    evidence = {t:all(row[t]["better"] for row in result.values()) for t in ("f25","policy")}
    growth = {t:evidence[t] and all(row[t]["growth_better"] for row in result.values()) for t in evidence}
    output = root/"scores.json"
    run.save(output,dict(submitted=signature,panels=details,summary=result,candidate=evidence,growth=growth),
             verify_only)
    if verify_only:
        run.save(output.with_suffix(".verified.json"),dict(record=sha(output)),False)
    print("Verified prequential shadow study",len(details),flush=True)


if __name__=="__main__":
    args = run.ep.options()
    audit(args.pilot,args.verify)
