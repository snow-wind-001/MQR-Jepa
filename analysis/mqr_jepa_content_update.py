"""Reconstruct explicit per-episode feature matrices, then score real native branches."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_raw_feedback as paired
from analysis import mqr_jepa_secant_images as vision
from analysis.mqr_jepa_intact_audit import TASKS, TRAIN, check, digest, read
from experiments import mqr_jepa_content_update as run

physical, src, sim, fit, sha = run.physical, run.src, run.sim, run.fit, run.sha
NAMES, VIEWS = run.NAMES, run.VIEWS
RING, OFF = NAMES.index("ring"), NAMES.index("frozen")
HORIZONS = run.finish.FRAMES


def dct(pixels: np.ndarray) -> np.ndarray:
    """Derive the 8x8 image codes with explicit block sums and separable cosine weights."""
    x = pixels.reshape(-1,16,14,16,14,3).sum(axis=(2,4),dtype=np.float64)/(196*255)
    basis = np.cos(np.outer(np.arange(8),np.arange(1,32,2))*np.pi/32.)/np.sqrt(8.)
    basis[0] = .25
    values = np.einsum("ki,bijc,lj->bckl",basis,x,basis,optimize=True)
    return values.reshape(*pixels.shape[:-3],192)


def memory(q: np.ndarray, kind: str) -> np.ndarray:
    """Replay each visible history from scratch. Do not consume the current increment."""
    n, dim = len(q),q.shape[-1]
    if kind=="constant":
        return np.ones((n,5,1))
    rows = []
    for j in range(5):
        if kind=="lag":
            a = np.zeros_like(q)
            a[:,:j] = q[:,:j][:,::-1]
            state = a.reshape(n,-1)
        elif kind=="sum":
            state = q[:,:j].sum(1)
        elif kind=="instant":
            state = q[:,j-1] if j else np.zeros((n,dim))
        else:
            state, pole = np.zeros((n,dim)),np.ones((n,1))
            order = list(range(j))
            if kind=="swap" and j>=3:
                order[1:3] = [2,1]
            for i in order:
                v = q[:,i]
                amplitude = np.linalg.norm(v,axis=1,keepdims=True)
                unit = np.divide(v,amplitude,out=np.zeros_like(v),where=amplitude!=0.)
                theta = np.arctan(amplitude)
                projection = np.sum(state*unit,axis=1,keepdims=True)
                state += unit*(projection*(np.cos(theta)-1.)+np.sin(theta)*pole)
                pole = pole*np.cos(theta)-projection*np.sin(theta)
            rows.append(np.column_stack((state,pole)))
            continue
        vec = np.column_stack((state,np.ones(n)))
        rows.append(vec/np.linalg.norm(vec,axis=1,keepdims=True))
    result = np.stack(rows,1)
    check(np.max(np.abs(np.linalg.norm(result,axis=-1)-1.))<1.e-12,"Norm drift")
    return result


def keys(inputs: run.Inputs, candidates: np.ndarray, y: np.ndarray, kind: str) -> tuple:
    n, width = len(y),inputs.actions.shape[-1]
    u = inputs.actions.astype(float).reshape(n,10,width)
    a = u.reshape(n,10,5,-1).mean(2)/np.sqrt(2*width/5)
    q = a if kind=="command" else np.concatenate((y/np.sqrt(2*y.shape[-1]),a),2)
    h = np.concatenate([memory(t,kind) for t in np.split(q,2,axis=1)],1)
    context = np.concatenate((np.ones((n,10,1)),h),2)/np.sqrt(2*width)
    phi = (u[...,None]*context[:,:,None]).reshape(n,10,-1)
    alt = (candidates.astype(float)[...,None]*context[:,None,5:,None]).reshape(n,5,5,-1)
    return phi, alt.cumsum(2)


def weight(codes: np.ndarray, observation: np.ndarray) -> np.ndarray:
    out = []
    for c,z in zip(codes,observation,strict=True):
        ratio = []
        for x,g,y in (c,z):
            d = g-x
            if d @ d <= 1.e-20:
                break
            ratio.append(((y-x) @ d)/(d @ d))
        out.append(1./(1.+4.*(ratio[0]-ratio[1])**2) if len(ratio)==2 else 0.)
    return np.array(out)


def explicit(v: run.Inputs, codes: np.ndarray, candidates: np.ndarray, mode: str) -> dict:
    """Separate ridge slopes and real writes, using explicit outer product coordinates."""
    n,d = len(v.start),v.start.shape[-1]
    y = np.diff(np.concatenate((v.start[:,:,None],v.predictions),2).astype(float),axis=2).reshape(n,10,d)
    phi, alt = keys(v,candidates,y,"ring" if mode.startswith("write_") else mode)
    delta = alt-alt[:,:1]
    a = phi @ phi.transpose(0,2,1)+np.eye(10)*.1
    inverse = np.linalg.inv(a)
    factors = inverse @ y
    varscale = (y*factors).sum((1,2))/(10*d)
    inner = delta.reshape(n,25,-1) @ phi.transpose(0,2,1)
    reduced = inner @ inverse
    variance = (delta*delta).sum(-1)-(reduced*inner).sum(-1).reshape(n,5,5)
    variance = variance.clip(0)*varscale[:,None,None]
    base = v.predictions[:,None,1]+(reduced @ y).reshape(n,5,5,d)
    if mode.startswith("write_"):
        phi,alt = keys(v,candidates,y,mode.split("_")[1])
    support = phi[:,:5].sum(1)
    coef = np.einsum("bajd,bd->baj",alt,support)/(1.+(support*support).sum(1))[:,None,None]
    z = np.stack((v.start[:,0],v.goal[:,0],v.start[:,1]),1).astype(float)
    c = weight(codes,z)
    if mode=="frozen":
        c.fill(0.)
    elif mode=="no_content":
        c.fill(1.)
    e = z[:,2]-v.predictions[:,0,-1]
    if mode=="negative":
        e *= -1
    innovation = coef[...,None]*(e*c[:,None])[:,None,None]
    radius = np.linalg.norm(v.goal[:,1]-z[:,2],axis=1)/2.
    factor = np.linalg.norm(innovation,axis=-1)
    cap = np.broadcast_to(radius[:,None,None],factor.shape)
    active = factor>cap
    innovation[active] *= (cap[active]/factor[active])[:,None]
    pred = base+innovation
    losses = np.mean((pred-v.goal[:,None,1,None])**2,axis=-1)+variance
    risk = .4*losses[:,:,2]+.35*losses[:,:,3]+.25*losses[:,:,4]
    best = np.array([next(j for j,r in enumerate(scores) if r<=min(scores)+1.e-12) for scores in risk])
    return dict(choice=best,risk=risk,confidence=c,condition=np.linalg.cond(a),beta=coef,
                correction=np.linalg.norm(innovation,axis=-1),variance=variance,prediction=pred)


def gap(x: np.ndarray, y: np.ndarray) -> float:
    check(x.shape==y.shape and np.isfinite(y).all() and np.allclose(x,y,rtol=1.e-9,atol=1.e-9),
          "Independent check failed")
    return float(np.max(abs(x-y),initial=0.))


def verify(v: run.Inputs, local: bool, observed: str, saved: dict) -> float:
    independent = paired.physical.alternative
    pixels = v.pixels.copy()
    if local:
        pixels[:,2] = independent.background(pixels[:,0],pixels[:,2])
    check(digest(pixels[:,2])==observed,"Wrong solver input")
    codes, requests = dct(pixels),independent.proposals(v.actions[:,1])
    peak = gap(codes,saved["codes"])
    check(np.array_equal(requests,saved["requests"]),"Changed standardized candidate")
    for i,kind in enumerate(NAMES[1:]):
        result = explicit(v,codes,requests,kind)
        check(set(saved)=={"codes","requests",*result} and
              all(z.shape==(len(requests),len(NAMES)-1,*result[k].shape[1:])
                  for k,z in saved.items() if k in result),"Extra or missing decision data")
        for k,z in result.items():
            expected = saved[k][:,i]
            if k=="choice":
                check(expected.dtype==np.int64 and np.array_equal(z,expected),"Different candidate selected")
            else:
                peak = max(peak,gap(z,expected))
        if kind in ("frozen","no_content","negative","write_swap","write_sum","write_lag"):
            check(np.array_equal(saved["variance"][:,i],saved["variance"][:,RING-1]),
                  "Altered nominal uncertainty")
    check(np.array_equal(saved["prediction"][:,OFF-1,0],v.predictions[:,1]),
          "Frozen Direct does not reproduce the nominal trajectory")
    return peak


def signature(args) -> tuple:
    folder,cache = run.roots(args)
    spec = read(folder/"design.json")
    book = read(folder/"choices.json")
    check(spec==run.design(args,spec["gpu"]) and book["design"]==sha(folder/"design.json")
          and spec["sources"].keys()==book["batches"].keys()
          and (args.pilot or read(folder/"choices.verified.json")==dict(record=sha(folder/"choices.json"))),
          "Missing or changed policies")
    return folder,cache,book


def decisions(args, cache: Path, book: dict) -> tuple:
    verified, peak = {}, 0.
    for key, live, views, seen in run.cases(args):
        record = fit.retrieve(cache/(key+".npz"),book["batches"][key])
        check(np.array_equal(live,record["active"]) and live.dtype==np.bool_
              and (live.any() or list(record)==["active"]),"Changed eligibility")
        a = np.zeros((len(live),2,len(NAMES)),np.int64)
        same = np.ones(len(live),bool)
        for j,v in enumerate(views):
            prefix = VIEWS[j]+"_"
            saved = {k[len(prefix):]:z for k,z in record.items() if k.startswith(prefix)}
            peak = max(peak,verify(v,bool(j),seen[j],saved))
            a[live,j,1:] = saved["choice"]
            if j:
                for u,t in zip(views[0][:-1],v[:-1],strict=True):
                    same[live] &= (u==t).reshape(len(u),-1).all(1)
                same[live] &= (saved["codes"]==record["raw_codes"]).all((1,2))
        check(np.array_equal(a[same,0],a[same,1]),"Same inputs yielded different decisions")
        verified[key] = (a,live,same)
        print("Rebuilt rank-one predictions",args.task,key,flush=True)
    check(verified.keys()==book["batches"].keys(),"Incomplete verification")
    return verified,peak


def signed(args) -> tuple:
    opts = run.upstream(args)
    path,recordings = physical.roots(opts)
    receipt = read(path/"submitted.json")
    audit = read(path/"audit.json")
    check(receipt["design"]==sha(path/"design.json") and physical.design(opts)==read(path/"design.json")
          and audit["submitted"]==sha(path/"submitted.json")
          and receipt["batches"].keys()==audit["batches"].keys()=={k for k,_,_ in physical.batches(args.pilot)}
          and (args.pilot or all(read(path/(k+".verified.json"))==dict(record=sha(path/(k+".json")))
                                 for k in ("submitted","audit"))),"Unverified raw trajectories")
    data = run.parent.parents(opts)
    return data,recordings,receipt,dict(raw=sha(path/"audit.json"),local=data.refs["audit"])


def align(a: np.ndarray, live: np.ndarray, raw: dict, local: dict) -> dict:
    """Both views executed the same prefix. Compare each arm on its own ending."""
    check(a.shape==(len(live),2,len(NAMES)) and not a[:,:,0].any() and not a[~live].any()
          and np.all((a>=0)&(a<5)) and np.all(local["active"][:,5:]==live[:,None])
          and all(np.array_equal(raw[k][:,0],local[k][:,0]) for k in raw)
          and np.all((raw["stop"]>25)==live[:,None]) and np.all((local["stop"][:,5:]>25)==live[:,None]),
          "Invalid paired decision")
    fields = {k:np.concatenate((raw[k],local[k][:,5:]),1) for k in ("stop","sent","effective","success")}
    done = ~live
    check(fields["success"][done].all() and np.all(fields["stop"][done]==fields["stop"][done,:1])
          and np.all((fields["stop"]>=1)&(fields["stop"]<=50))
          and np.all((fields["stop"]==50)|fields["success"])
          and not fields["sent"][done].any() and not fields["effective"][done].any(),
          "Inconsistent early hit or phantom suffix")
    ids = a + np.array([0,5])[None,:,None]
    i = np.arange(len(live))[:,None,None]
    y = fields["success"][i,ids]
    result = dict(action=a,live=live,success=y,oracle=fields["success"].reshape(len(live),2,5).any(2))
    for name in ("sent","effective"):
        result[name] = np.stack([paired.ref.changed(fields,u,name,u[:,RING]) for u in ids.transpose(1,0,2)],1)
        result["direct_"+name] = np.stack([paired.ref.changed(fields,u,name,u[:,0])
                                            for u in ids.transpose(1,0,2)],1)
        result["cross_"+name] = np.column_stack([paired.changed(fields,t[:,0],t[:,1],name)
                                                 for t in ids.transpose(2,0,1)])
        if name=="effective":
            check(not (result[name]&~result["sent"]).any() and
                  not (result["cross_effective"]&~result["cross_sent"]).any(),"Actuation without request")
    check(np.all((y==y[:,:,[RING]])|result["sent"]) and np.all((y[:,0]==y[:,1])|result["cross_sent"])
          and np.all((y==y[:,:,:1])|result["direct_sent"])
          and not (result["direct_effective"] & ~result["direct_sent"]).any(),
          "Different outcomes without issued changes")
    return result


def observe(model, pre: tuple, local: dict, record: dict) -> dict:
    """For nominal requests only, check both upstream visual encoders at live snapshots."""
    live = record["active"]
    keep = local["stop"][:,[0,5],None]>=np.asarray(HORIZONS)
    frames = local["frames"][:,[0,5]]
    check(not frames[~keep].any() and not keep[~live].any(),"Post-terminal frames")
    shape = (len(live),2,len(NAMES)-1)
    output = dict(valid=keep,mse=np.zeros((*shape,len(HORIZONS))),
                  condition=np.zeros(shape),confidence=np.zeros(shape),coef=np.zeros(shape),
                  size=np.zeros(shape),modified=np.zeros(shape,bool))
    z = np.zeros((*keep.shape,192))
    if keep.any():
        encoded = run.plan.visual.encode(model,pre[1],frames[keep])["z"]
        alternate = vision.encode(model,pre[0],frames[keep])["z"]
        check(np.array_equal(encoded,alternate),"Changed nominal observations")
        z[keep] = encoded
    if live.any():
        for j,k in enumerate(VIEWS):
            v = record[k+"_prediction"][:,:,0]
            p = v[:,:,[0,2,4]]
            error = np.mean((p-z[live,j,None])**2,axis=-1)
            output["mse"][live,j] = np.where(keep[live,j,None],error,0.)
            output["modified"][live,j] = (v!=v[:,[OFF-1]]).any((2,3))
            for name in ("condition","confidence"):
                output[name][live,j] = record[k+"_"+name]
            output["coef"][live,j] = record[k+"_beta"][:,:,0,-1]
            output["size"][live,j] = record[k+"_correction"][:,:,0,-1]
    return output


def measured(args, cache: Path, book: dict, verified: dict, evidence: tuple) -> dict:
    from sdpa_policy import sdpa_kernel_context
    from experiments.mqr_jepa_predictor_tokens import preprocess

    data,recordings,receipt,_ = evidence
    fields = ("success","stop",*run.finish.FIELDS)
    rows = {}
    pre = preprocess()
    batches = physical.batches(args.pilot)
    with sdpa_kernel_context("math"):
        for w in sorted({t for k,t,s in batches}):
            with src.network(args.task,w) as model:
                for key,weight,sl in batches:
                    if weight!=w:
                        continue
                    decisions_,live,same = verified[key]
                    raw = run.plan.get(recordings/(key+".npz"),receipt["batches"][key]["arrays"],fields)
                    local = run.plan.get(data.cache/(key+".npz"),data.physical["batches"][key]["arrays"],
                                         (*fields,"active","frames"))
                    row = align(decisions_,live,raw,local)
                    original = fit.retrieve(cache/(key+".npz"),book["batches"][key])
                    row.update(observe(model,pre,local,original))
                    row.update(origin=np.asarray(data.cfg["origins"][sl],np.int64),weight=np.full(len(live),w),
                               equal=same)
                    rows[key] = row
    return paired.combine([rows[k] for k,w,sl in batches])


def effects(rows: dict) -> np.ndarray:
    raw,local = rows["success"].astype(int).transpose(1,0,2)
    delta = local[:,RING]-local[:,OFF]
    return np.column_stack([*(raw[:,RING]-raw[:,j] for j in range(len(NAMES)) if j!=RING),
                            local[:,RING]-local[:,0],delta,local[:,0]-raw[:,0],
                            delta-(raw[:,RING]-raw[:,OFF])])


def statistics(tasks: list, draws: int = 10000) -> dict:
    rng = np.random.default_rng(186689)
    values = np.concatenate([effects(t) for t in tasks])
    weights = np.zeros((len(TRAIN),len(run.CONTRASTS)),int)
    boot = np.zeros((draws,len(run.CONTRASTS)))
    for t in tasks:
        contrasts = effects(t)
        for j,w in enumerate(TRAIN):
            d = contrasts[t["weight"]==w]
            check(len(d)==256,"Unbalanced checkpoint")
            weights[j] += d.sum(0)
            for start in range(0,draws,100):
                b = boot[start:start+100]
                b += d[rng.integers(len(d),size=(len(b),len(d)))].sum(1)
    check(len(values)==len(tasks)*768,"Incomplete panel")
    boot /= len(values)
    signs = np.array(list(product((-1,1),repeat=len(TRAIN))))
    table = {}
    for k,d,y,w in zip(run.CONTRASTS,values.T,boot.T,weights.T,strict=True):
        table[k] = dict(net=int(d.sum()),mean=float(d.mean()),interval=np.quantile(y,[.025,.975]).tolist(),
                        frequencies=np.bincount(d+2,minlength=5).tolist(),p=paired.exact(d),
                        weights=w.tolist(),weight_p=float((np.abs(signs@w)>=abs(w.sum())).mean()))
    order = sorted(table,key=lambda k:table[k]["p"])
    acc = 0.
    for j,k in enumerate(order):
        acc = min(1.,max(acc,(len(order)-j)*table[k]["p"]))
        table[k]["holm"] = acc
    return table


def summarize(rows: dict) -> dict:
    y,w,live = (rows[k] for k in ("success","weight","live"))
    result = dict(n=len(y),live=int(live.sum()),matched=int((rows["equal"]&live).sum()),cross={})
    result["contrasts"] = {k:int(d.sum()) for k,d in zip(run.CONTRASTS,effects(rows).T,strict=True)}
    result["by_weight"] = {str(t):dict(n=int((w==t).sum()),live=int(live[w==t].sum()),
                           contrasts=effects(rows)[w==t].sum(0).tolist(),
                           sent=rows["sent"][w==t].sum(0).tolist(),
                           effective=rows["effective"][w==t].sum(0).tolist()) for t in TRAIN}
    for i,key in enumerate(VIEWS):
        result[key] = dict(oracle=int(rows["oracle"][:,i].sum()),observed=rows["valid"][:,i].sum(0).tolist())
        for j,name in enumerate(NAMES):
            win = y[:,i,j]
            row = dict(success=int(win.sum()),after=int(win[live].sum()),saved=int((y[:,i,RING]&~win).sum()),
                       lost=int((~y[:,i,RING]&win).sum()),sent=int(rows["sent"][:,i,j].sum()),
                       effective=int(rows["effective"][:,i,j].sum()),
                       vs_direct=dict(saved=int((win&~y[:,i,0]).sum()),lost=int((~win&y[:,i,0]).sum()),
                                      sent=int(rows["direct_sent"][:,i,j].sum()),
                                      effective=int(rows["direct_effective"][:,i,j].sum())),
                       histogram=np.bincount(rows["action"][live,i,j],minlength=5).tolist(),
                       weights=[int(win[w==t].sum()) for t in TRAIN])
            if j:
                row.update(modified=int(rows["modified"][live,i,j-1].sum()),mse=[])
                for n in ("condition","confidence","coef","size"):
                    x = rows[n][live,i,j-1]
                    row[n] = [float(x.min()),float(x.mean()),float(x.max())] if x.size else None
                for t in range(len(HORIZONS)):
                    x = rows["mse"][rows["valid"][:,i,t],i,j-1,t]
                    row["mse"].append(float(x.mean()) if x.size else None)
            result[key][name] = row
    for j,name in enumerate(NAMES):
        a,b = y[:,0,j],y[:,1,j]
        result["cross"][name] = dict(saved=int((b&~a).sum()),lost=int((a&~b).sum()),
                                      sent=int(rows["cross_sent"][:,j].sum()),
                                      effective=int(rows["cross_effective"][:,j].sum()))
    return result


def history(width: int) -> dict:
    """Per-episode first-plan tensors, including cached pixels. No allocator or batch-padding estimate."""
    common = 7*192+25*width
    rgb = 2*224*224*3
    code = 2*192
    dims = {k:(1 if k=="constant" else 1+width if k=="command" else
               1+5*(192+width) if k in ("lag","write_lag") else 1+192+width) for k in NAMES[1:]}
    return dict(first_plan_fp32=common,start_and_target_uint8=rgb,first_codes_fp64=code,
                retained_input_bytes=4*common+rgb,policy_input_bytes=4*common+8*code,
                prefix_width=dims,hybrid_nominal_width=dims["ring"],blocks=5,
                note="Codes replace pixels at the decision interface. Hybrids compute two sets of prefixes.")


def audit(args) -> None:
    root,cache,book = signature(args)
    checked,error = decisions(args,cache,book)
    # No continuation receipts or final frames have been opened above this boundary.
    evidence = signed(args)
    rows = measured(args,cache,book,checked,evidence)
    check(len(set(rows["origin"][:,0]))==len(rows["live"])==(16 if args.pilot else 768)
          and signature(args)[2]==book and signed(args)[-1]==evidence[-1],"Changed signed sources")
    arrays = fit.retain(cache/"outcomes.npz",rows,args.verify)
    sim.write(root/"outcomes.json",dict(choices=sha(root/"choices.json"),physical=evidence[-1],
              arrays=arrays,summary=summarize(rows),error=error,history=history(len(evidence[0].cfg["scale"][0]))),
              args.verify)
    print("Verified conditional predictions and native decisions",args.task,len(rows["live"]),flush=True)


def aggregate(verify: bool) -> None:
    rows,summaries,signatures = [],{},{}
    for task in TASKS:
        args = argparse.Namespace(task=task,pilot=0,nvidia=False)
        root,cache,book = signature(args)
        rec = read(root/"outcomes.json")
        signatures[task] = sha(root/"outcomes.json")
        check(rec["choices"]==sha(root/"choices.json") and rec["physical"]==signed(args)[-1]
              and read(root/"outcomes.verified.json")==dict(record=signatures[task]),"Unverified comparison")
        data = fit.retrieve(cache/"outcomes.npz",rec["arrays"])
        summaries[task] = summarize(data)
        check(len(set(data["origin"][:,0]))==768 and rec["summary"]==summaries[task],"Changed scores")
        rows.append(data)
    nonnegative = sum(t["contrasts"]["raw_ring_minus_direct"]>=0 for t in summaries.values())
    stats = statistics(rows)
    sim.write(src.OUT/"content_update.json",dict(receipts=signatures,tasks=summaries,
              total=summarize(paired.combine(rows)),effects=stats,
              advance=nonnegative>=3 and stats["raw_ring_minus_direct"]["net"]>0),verify)
    print("Verified four-task content-weighted update contrasts",flush=True)


if __name__=="__main__":
    args = run.options(__doc__,True)
    if args.task=="all":
        aggregate(args.verify)
    else:
        audit(args)
