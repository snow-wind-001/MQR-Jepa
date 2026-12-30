"""Check every contact Jacobian, issued native command and first-hit stop independently."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_patch_control as actuator
from analysis import mqr_jepa_object_gradient as gradient
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read
from analysis.mqr_jepa_predictor_content import contrast
from experiments import mqr_jepa_object_control as run

fit,sha,replay,physical = run.fit,run.sha,actuator.replay,run.physical
OUT = run.OUT/"outcomes.json"


def close(a: np.ndarray,b: np.ndarray,threshold: float,tag: str) -> float:
    check(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),"Bad "+tag)
    d = float((abs(a-b)/(1.+abs(b))).max(initial=0.))
    check(d<=threshold,f"Inconsistent {tag} {d}")
    return d


def independent_step(jac: np.ndarray,err: np.ndarray,usable: np.ndarray,
                     u: np.ndarray,a: np.ndarray,scale: float) -> dict:
    """Solve the eight-variable ridge problem directly, outside torch's four-variable solve."""
    jt = jac.transpose(0,2,1)
    rhs = jt@err[:,:,None]
    solution = np.linalg.solve(jt@jac+.25*np.eye(8),rhs)[:,:,0]
    raw = np.einsum("ni,itd->ntd",solution,gradient.columns())*scale
    s = np.linalg.svd(jac,compute_uv=False)
    enabled = usable & (s[:,0]>1.e-8)
    cap = np.maximum(0.,scale-np.linalg.norm(a.astype(float)-u,axis=2))
    length = np.linalg.norm(raw[:,:20],axis=2)
    peak = np.maximum(length,length[:,::-1])
    limit = np.minimum(cap[:,:20],.15*scale)
    fraction = np.divide(limit,peak,out=np.ones_like(peak),where=peak>0.)
    factor = np.minimum(1.,fraction.min(1))*enabled
    return dict(singular=s,enabled=enabled,factor=factor,proposal=raw,command=raw*factor[:,None,None])


def derivatives(key: str,views: dict,history: np.ndarray,parameters: dict,
                scale: float,coeff: list) -> tuple:
    """Check the actual four-coordinate derivatives via 16 displaced independent rollouts."""
    mode,method = run.MODES[key]
    u,a = views["nominal"],views["adjusted"]
    delta = np.diff(np.concatenate([views["start"][:,None],views["path"]],axis=1),axis=1)
    features = (views["cls_late"],views["goal_cls_late"],history[:,-1],u,views["start"],delta)
    expected = gradient.reference(parameters[mode],mode,method,features,coeff,scale)
    values = {field:views[key+"_"+field] for field in
              ("pose","derivative","desired","valid","command","factor","proposal","singular","enabled")}
    errors = {}
    for field,target in zip(("pose","derivative","desired","valid"),expected,strict=True):
        if field=="valid":
            check(values[field].dtype==np.bool_ and np.array_equal(values[field],target),"Validity changed")
        else:
            errors[field] = close(values[field],target,1.e-5 if field=="derivative" else 1.e-9,field)
    jac = values["derivative"]
    evidence = independent_step(jac,values["desired"]-values["pose"],values["valid"],u,a,scale)
    for k,v in evidence.items():
        if k=="enabled":
            check(values[k].dtype==np.bool_ and np.array_equal(v,values[k]),"Different activation")
        elif k=="singular":
            d = float((abs(values[k]-v)/(1.+v[:,:1])).max(initial=0.))
            check(d<1.e-7,"Singular spectrum mismatch")
            errors[k] = d
        else:
            errors[k] = close(values[k],v,1.e-9,k)
    s = evidence["singular"]
    rank = (s>1.e-8*(1.+s[:,0:1])).sum(1)
    if mode.endswith("last") or method in ("reset","current"):
        check((rank<=2).all(),"Unexpected last-block rank")
    if mode=="dream":
        check(not jac.any() and not values["command"].any(),"Visual-only adjustment")
    values.update(svd=s,rank=rank)
    return values,errors


def verify_sum(plan: np.ndarray,base: np.ndarray,u: np.ndarray,step: np.ndarray,limit: float) -> np.ndarray:
    """Forbid spending the full budget twice or moving the final actuator command."""
    check(plan.dtype==base.dtype==u.dtype==np.float32 and step.dtype==np.float64
          and plan.shape==base.shape==u.shape==step.shape==(len(plan),25,2)
          and np.isfinite(plan).all() and not step[:,20:].any() and np.array_equal(plan[:,20:],base[:,20:]),
          "Invalid precision, layout or changed final block")
    check(np.array_equal((base.astype(float)+step).astype(np.float32),plan),"Not the actual rounded proposal")
    shift = plan.astype(float)-base
    rounding = abs(np.spacing(plan).astype(float))*.5+1.e-13
    error = np.linalg.norm(shift.sum(1),axis=1)
    check((abs(shift.sum(1))<=rounding[:,:20].sum(1)+1.e-11).all(),"Actuator endpoint changed")
    # Include the preceding rounding of A only for the combined physical action limit.
    budget = rounding+abs(np.spacing(base).astype(float))*.5
    check((np.linalg.norm(plan.astype(float)-u,axis=2)<=limit+np.linalg.norm(budget,axis=2)).all()
          and (np.linalg.norm(step,axis=2)<=.15*limit+1.e-12).all(),"Action budget exceeded")
    return error


def correction(mode: str,values: dict,views: dict,limit: float) -> tuple:
    u,a = views["nominal"],views["adjusted"]
    plan = views["plan_"+mode]
    start = u if mode in ("off","b") else a
    if mode in ("off","a"):
        check(np.array_equal(plan,start),"Disabled path correction changed actions")
        return None,None
    step = values["command"].copy()
    if mode=="opposite":
        step *= -1.
    if mode=="reverse":
        step[:,:20] = step[:,:20][:,::-1].copy()
    error = verify_sum(plan,start,u,step,limit)
    return dict(visible=values["valid"],enabled=values["enabled"],
                requested=np.linalg.norm(values["proposal"],axis=(1,2)),factor=values["factor"],
                rank=values["rank"],singular=values["svd"],endpoint=error),plan.astype(float)-start


def verify_plans(views: dict,history: np.ndarray,nominal: np.ndarray,limit: float,choices: tuple,
                 coeff: dict,parameters: dict) -> tuple:
    check(np.array_equal(nominal,views["nominal"]),"Wrong nominal command")
    err,_ = actuator.validate_plan(views,"late",history,nominal,views["adjusted"],coeff,{},limit)
    errors,records,cache = {"actuator":err},{},{}
    for method in choices:
        name = run.estimator(method)
        if name is not None and name not in cache:
            cache[name],errors[name] = derivatives(name,views,history,parameters,limit,coeff["boundary"])
        records[method] = correction(method,cache.get(name),views,limit)
    return records,errors


def measured(stats: tuple,i: int,n: int) -> dict | None:
    """Counts toward B attribution require an actual issued change before the arm stopped."""
    row,shift = stats
    if row is None:
        return None
    check(0<n<=25,"Bad command interval")
    delta = shift[i]
    factor = float(row["factor"][i])
    proposal = float(row["requested"][i])
    valid,enabled = bool(row["visible"][i]),bool(row["enabled"][i])
    issued = np.linalg.norm(delta[:n],axis=1)
    return dict(visible=valid,enabled=enabled,proposal=proposal,factor=factor,
                rank=int(row["rank"][i]),singular=row["singular"][i].tolist(),
                clipped=bool(enabled and proposal>0 and factor<1.),
                planned=bool(delta.any()),sent=bool(issued.any()),
                length=float(np.linalg.norm(delta)),delivered=float(np.linalg.norm(issued)),
                endpoint=float(row["endpoint"][i]))


def distances(prefix: dict,values: dict,key: str,other: str) -> dict:
    """State distances only when both issued every command up to t25, including a t25 hit."""
    a,b = (prefix[run.BRANCHES[k][0]][-1] for k in (key,other))
    live = (values[key]["stops"]>=25)&(values[other]["stops"]>=25)
    check(a.shape==b.shape==(len(live),10),"Unexpected native state")
    d = a[live]-b[live]
    return dict(pusher=np.linalg.norm(d[:,:2],axis=1).tolist(),
                block=np.linalg.norm(d[:,4:6],axis=1).tolist(),
                degrees=abs(np.angle(np.exp(1j*d[:,6]),deg=True)).tolist())


def episode_rows(meta: dict,origins: list,values: dict,errors: dict,diagnostics: dict) -> list:
    rows = [dict(weight=meta["weight"],draw=meta["draw"],slot=i,source=e,start=t,arms={})
            for i,(e,t) in enumerate(origins)]
    for key,v in values.items():
        first,peak,rms = replay.difference(v,values["frozen"])
        when,magnitude,_ = replay.difference(v,values[run.PRIMARY])
        early,slots,late = diagnostics[key]
        for i,r in enumerate(rows):
            stop = int(v["stops"][i])
            r["arms"][key] = dict(stop=stop,success=int(v["success"][i]),
                issued=digest(v["sent"][i,:stop]),first=int(first[i]),peak=float(peak[i]),
                rms=float(rms[i]),first_to_primary=int(when[i]),peak_to_primary=float(magnitude[i]),
                final_error=errors[key][i].tolist(),initial=measured(early,i,min(25,stop)),
                replan=measured(late,slots[i],stop-25) if stop>25 else None)
    return rows


def case_receipt(key: str,signature: str) -> dict:
    receipt = run.OUT/"cells"/(key+".json")
    check(sha(receipt)==signature,"Changed episode file")
    data = read(receipt)
    check(set(data["arms"])==set(run.BRANCHES) and set(data["groups"])==set(run.PREFIXES),
          "Incomplete panel")
    old = run.base.OUT/"cells"/(key+".json")
    check(sha(old)==read(run.base.OUT/"receipts.json")["cells"][key],"Changed paired reference")
    previous = read(old)
    check(all(data[k]==previous[k] for k in ("origins","scale","limit"))
          and data["arms"]["frozen"]==previous["arms"]["frozen"]
          and data["arms"]["actuator"]==data["arms"]["dream"]==previous["arms"]["late_both"],
          "Unmatched Direct or actuator-only policies")
    return data


def cell(model,processor,scale,nets,archive,pool,key: str,meta: dict,signed: str,coeff: dict,
         parameters: dict) -> tuple:
    folder = run.CACHE/key
    case = case_receipt(key,signed)
    reference = physical.baseline(key,meta)
    x,goal,private,previous = replay.reconstruct(archive,reference["starts"])
    stats,limit = run.base.checked_input(reference,scale,previous)
    check(case["origins"]==reference["starts"] and np.array_equal(stats,case["scale"])
          and limit==case["limit"],"Opening mismatch")
    first = fit.retrieve(folder/"initial.npz",case["first"])
    nominal,moments = actuator.vision.verify(model,processor,scale,x,goal,previous,case["call"],first,
                                            nets.actuator.readers,run.STAGES)
    early,checks = verify_plans(first,previous,nominal,limit,run.PREFIXES,coeff,parameters)
    values,residuals,diagnostics,paths = {},{},{},{}
    audit = dict(initial=checks,replan={})
    for name,receipt in case["groups"].items():
        calls = receipt["calls"]
        after = fit.retrieve(folder/("after_"+name+".npz"),receipt["arrays"])
        slots = after["slots"]
        paths[name] = after["prefix"]
        check(calls[0]==case["call"] and len(calls)==1+bool(len(slots))
              and np.array_equal(paths[name][:2],paths[next(iter(paths))][:2]),"Changed reset or observation")
        issued = first["plan_"+name]
        original = None
        branches = {k:b for k,(a,b) in run.BRANCHES.items() if a==name}
        for arm,mode in branches.items():
            v = values[arm] = fit.retrieve(folder/(arm+".npz"),case["arms"][arm])
            images,residuals[arm] = actuator.delivery(private,meta["draw"],pool,issued,after,v)
            if arm=="frozen":
                physical.check_baseline(reference,receipt,dict(v,slots=slots,prefix=paths[name]))
            if len(slots):
                if original is None:
                    original = images
                    past = issued[slots,-5:].copy()
                    u,gap = actuator.vision.verify(model,processor,scale,images,goal[slots],past,calls[1],
                                                   after,nets.actuator.readers,run.STAGES)
                    moments = max(moments,gap)
                    choices = tuple(dict.fromkeys(branches.values()))
                    late,audit["replan"][name] = verify_plans(after,past,u,limit,choices,coeff,parameters)
                check(np.array_equal(original,images) and np.array_equal(after["plan_"+mode],v["plan"]),
                      "Wrong history or executed second plan")
            diagnostics[arm] = (early[name],dict(zip(slots,range(len(slots)),strict=True)),
                                late[mode] if len(slots) else None)
    audit["moments"] = moments
    distances25 = {key+"_"+other:distances(paths,values,key,other)
                   for key,other in (("ring","actuator"),("object","frozen"),("ring","opposite"),
                                     ("ring","reverse"),("ring","ring_reset"),("ring","ring_swap"))}
    return episode_rows(meta,case["origins"],values,residuals,diagnostics),audit,distances25


def funnel(rows: list) -> dict:
    if not rows:
        return {}
    s = np.asarray([r["singular"] for r in rows])
    out = dict(n=len(rows),rank=np.bincount([r["rank"] for r in rows],minlength=5).tolist(),
               singular_median=np.median(s,axis=0).tolist(),
               requested=sum(r["enabled"] and r["proposal"]>0 for r in rows),
               permitted=sum(r["enabled"] and r["proposal"]>0 and r["factor"]>0 for r in rows),
               max_endpoint=float(max(r["endpoint"] for r in rows)))
    out.update({k:sum(r[k] for r in rows) for k in ("visible","enabled","clipped","planned","sent")})
    out.update({k:float(np.mean([r[k] for r in rows])) for k in ("factor","proposal","length","delivered")})
    check(out["n"]>=out["visible"]>=out["enabled"]>=out["requested"]>=out["permitted"]
          >=out["planned"]>=out["sent"],"Inconsistent command attribution")
    return out


def displacement(cases: list) -> dict:
    result = {}
    for key,row in cases[0].items():
        result[key] = {}
        for metric in row:
            x = np.concatenate([a[key][metric] for a in cases])
            result[key][metric] = dict(n=len(x),mean=float(x.mean()) if len(x) else None,
                                        quantiles=np.quantile(x,[.5,.9,1.]).tolist() if len(x) else [])
    return result


def summarize(rows: list,cases: list) -> dict:
    out = {ref:{k:replay.paired(rows,k,ref) for k in run.BRANCHES} for ref in ("frozen",run.PRIMARY)}
    out["distance"] = displacement(cases)
    out["delivery"] = {k:{part:funnel([t for r in rows if (t:=r["arms"][k][part]) is not None])
                          for part in ("initial","replan")} for k in run.BRANCHES}
    data = sorted(rows,key=lambda r:(r["weight"],r["draw"],r["slot"]))
    y = {k:np.array([r["arms"][k]["success"] for r in data]).reshape(3,600) for k in run.BRANCHES}
    out["interaction"] = contrast(y["ring"]-y["actuator"]-y["object"]+y["frozen"])
    out["primary"] = {}
    for name in run.BRANCHES:
        d = y[run.PRIMARY]-y[name]
        out["primary"][name] = dict(net=int(d.sum()),by_weight=d.sum(1).tolist(),
            rescued=int((d>0).sum()),harmed=int((d<0).sum()),contrast=contrast(d))
    return out


@torch.inference_mode()
def audit(verify: bool,workers: int) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    gpu = run.base.e1.bind_gpu()
    table = run.observer.frames.groups()
    expected = {k:m for k,m in table.items() if m["panel"] in physical.PANELS}
    spec = run.design(table,gpu)
    path = run.OUT/"receipts.json"
    book = read(path)
    check(len(expected)==36 and book["design"]==sha(run.OUT/"design.json")
          and read(run.OUT/"design.json")==spec and set(book["cells"])==set(expected)
          and 1<=workers<=8,"Different contact trials")
    settings = run.study.records(gpu)
    _,_,inventory = run.observer.study.inputs()
    coeff = run.base.motion.inputs()["coefficients"]
    _,processor = fit.tokens.preprocess()
    scales = run.observer.cached.scaling(None,table)
    records = {k:[] for k in physical.PANELS}
    distances25 = {k:[] for k in physical.PANELS}
    errors = {}
    with h5py.File(run.study.clips.SOURCE,"r") as archive,sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        for w in TRAIN:
            model = fit.checkpoint(w,inventory["weights"][str(w)])
            nets = run.networks(w,gpu)
            initial = run.hashes(model,nets)
            pars = {mode:run.study.parameters(w,mode,settings)[1] for mode in run.cp.od.MODES}
            for key,meta in sorted(expected.items()):
                if meta["weight"]!=w:
                    continue
                panel = meta["panel"]
                row,errors[key],distance = cell(model,processor,scales[panel],nets,archive,pool,key,meta,
                                                book["cells"][key],coeff,pars)
                distances25[panel].append(distance)
                records[panel].extend(row)
                print("Rebuilt contact controls",key,flush=True)
            check(run.hashes(model,nets)==initial,"Changed evaluation weights")
            del model,nets,pars
            gc.collect()
            torch.cuda.empty_cache()
    check(book==read(path) and spec==run.design(run.observer.frames.groups(),gpu),"Changed submissions")
    summary = {k:summarize(records[k],distances25[k]) for k in records}
    passed = all(scores["primary"][name]["net"]>0 for scores in summary.values()
                 for name in ("actuator","frozen"))
    run.study.clips.save(OUT,dict(submissions=sha(path),summary=summary,records=records,
                                  checks=errors,positive_both=passed),verify)
    print("Verified contact outcomes",len(errors),len(run.BRANCHES),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    cli.add_argument("--workers",type=int,default=4)
    options = cli.parse_args()
    audit(options.verify,options.workers)
