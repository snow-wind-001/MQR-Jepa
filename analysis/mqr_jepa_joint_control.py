"""Independent constrained solve, physical re-execution and clustered PushT comparisons."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_adjoint_control as adjoint
from analysis import mqr_jepa_motion_control as statistics
from analysis import mqr_jepa_patch_control as patch
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_predictor_confirmation import holm
from analysis.mqr_jepa_predictor_source_signs import flips
from experiments import mqr_jepa_joint_control as run

sha,fit,base,replay = run.sha,run.fit,run.base,patch.replay


def directions(gradient: np.ndarray, j: np.ndarray, e: np.ndarray, valid: np.ndarray,
               sigma: np.ndarray, protect: bool) -> tuple:
    """Explicit Kronecker projector and constrained KKT systems for the active rows."""
    n = len(e)
    block = np.vstack((np.repeat(np.eye(4)-np.full((4,4),.25),5,axis=0),np.zeros((5,4))))
    matrix = np.kron(block,np.diag(np.linalg.norm(sigma)/np.sqrt(2.)/sigma))
    q = gradient.astype(float).reshape(n,50)@matrix
    j = np.where(valid[:,None,None],j,0.).astype(float)
    e = np.where(valid[:,None],e,0.).astype(float)
    free = np.zeros((n,8))
    step = free.copy()
    for i in range(n):
        # Independent augmented least squares gives the unconstrained direction.
        design = np.vstack((j[i],.5*np.eye(8)))
        rhs = np.r_[e[i],np.zeros(8)]
        free[i] = np.linalg.lstsq(design,rhs,rcond=None)[0]
        if protect and q[i]@free[i] > 0.:
            normal = q[i]/np.linalg.norm(q[i])
            system = np.zeros((9,9))
            system[:8,:8] = design.T@design
            system[8,:8] = system[:8,8] = normal
            step[i] = np.linalg.solve(system,np.r_[design.T@rhs,0.])[:8]
        else:
            step[i] = free[i]
    return free,step,q,(step@matrix.T).reshape(n,25,2)


def fraction(a: np.ndarray, r: np.ndarray, sigma: np.ndarray, both: bool) -> tuple:
    """Bisection using the quadratic inequality, stable at a saturated tangent."""
    n = len(a)
    cap = np.maximum(.20**2,np.sum(a*a,2))
    cross = (r*a).sum(2)
    if both:
        cross = abs(cross)
    size = (r*r).sum(2)
    space = cap-np.sum(a*a,2)
    lo,hi = np.zeros(n),np.ones(n)
    for _ in range(60):
        w = (lo+hi)*.5
        t = w[:,None]
        ok = np.all(t*(2*cross+t*size)<=space,1)
        lo,hi = np.where(ok,w,lo),np.where(ok,hi,w)
    length = np.linalg.norm(r*sigma,axis=-1).max(1)
    contact = .15*np.sqrt((sigma**2).mean())/np.maximum(length,1.e-250)
    return lo,np.minimum(lo,contact)


def verify_one(gradient: np.ndarray, step: np.ndarray, u: np.ndarray, sigma: np.ndarray,
               linear: dict, report: dict, name: str) -> dict:
    """Validate direction, shrinkage, physical convention and monotonicity, independently."""
    valid = linear["valid"]
    jac = linear["derivative"]
    error = linear["desired"]-linear["pose"]
    active = valid & (np.abs(jac).max((1,2))>0.)
    protect = name not in ("free","contact_limit")
    free,x,q,r = directions(gradient,jac,error,valid,sigma,protect)
    base = step.astype(float).reshape(-1,25,2)
    if name=="contact_limit":
        base.fill(0.)
    limit,scale = fraction(base,r,sigma,name in ("positive","negative"))
    scale[~active] = 0.
    if name=="negative":
        x,r = -x,-r
    conflict = (q*free).sum(1)
    check(np.all((report["conflict"]==(conflict>0))|(abs(conflict)<1.e-12)) and
          np.array_equal(active,report["enabled"]), "Incorrect activated constraint")
    delta = scale[:,None,None]*r
    final = base+delta
    linear_change = np.einsum("ij,ij->i",gradient.reshape(len(q),50).astype(float),delta.reshape(len(q),50))
    adjusted = x*scale[:,None]
    loss = np.square(error-(jac@adjusted[:,:,None])[:,:,0]).sum(1)+.25*np.square(adjusted).sum(1)
    gain = np.square(error).sum(1)-loss
    expected = dict(free=free,direction=x,motor_limit=limit,fraction=scale,contact=delta,
                    pose_gain=gain,derivative=linear_change)
    gaps = {}
    for k,value in expected.items():
        actual = report[k]
        gap = float(np.max(abs(value-actual)))
        check(value.shape==actual.shape and np.isfinite(actual).all()
              and np.allclose(value,actual,atol=1.e-9,rtol=1.e-9), f"Changed {name} {k} {gap}")
        gaps[k] = gap
    a = report["actions"]
    measured = report["contact"]
    check(np.array_equal(u+(base+measured).reshape(u.shape).astype(u.dtype),a)
          and np.max(np.abs((a-u).astype(float)-final.reshape(u.shape)))<1.e-6
          and abs(measured.sum(1)).max()<1.e-11 and not measured[:,20:].any()
          and np.linalg.norm(final,axis=-1).max()<=.2000001
          and np.linalg.norm(delta*sigma,axis=-1).max()<=.15*np.sqrt((sigma**2).mean())+1.e-10,
          "Rounding, endpoint or budget discrepancy")
    if name!="negative":
        check(np.all(gain>=-1.e-9) and (not protect or np.all(linear_change<=1.e-9)),
              "Local model protection failed")
    magnitude = np.linalg.norm(delta,axis=-1).max(1)
    return dict(gaps=gaps,valid=int(active.sum()),conflict=int(report["conflict"].sum()),
                clipped=int(((scale<1.-1.e-10)&active).sum()),zero=int((magnitude<=1.e-7).sum()),
                small=int((magnitude<=1.e-4).sum()),maximum=float(magnitude.max()),
                blocked=int(((limit<=1.e-7)&active).sum()),base_boundary=int(
                    (np.linalg.norm(base[:,:20],axis=2).max(1)>=.199999).sum()),
                scale=scale.tolist(),peak=magnitude.tolist(),contact_improvement=gain.tolist(),
                jepa_change=linear_change.tolist())


def verify_plans(old: dict, adj: dict, actor: dict, b: dict, data: dict) -> dict:
    stats = np.asarray(old["scale"])
    u,g,step = (adj[k] for k in ("first_proposed","first_gradient","first_step"))
    adjoint.independent_steps(g,adj["first_loss"],"blocks",step)
    signed = dict(frozen=b["plan_off"],contact=b["plan_b"],backward=run.inverse_transform(adj["first"],stats),
                  actor_ring=run.inverse_transform(actor["first"],stats))
    methods = {**run.METHODS,**{k:"ring" for k in ("free","positive","negative","contact_limit")}}
    checks = {}
    fields = ("pose","derivative","desired","valid")
    check(set(data)=={*("motor_"+k for k in run.PREFIXES),
                       *(name+"_"+k for name in methods for k in run.control.Joint._fields)},
          "Changed method grid")
    for name,key in methods.items():
        record = {k:data[name+"_"+k] for k in run.control.Joint._fields}
        local = {k:b[key+"_"+k] for k in fields}
        checks[name] = verify_one(g,step,u,stats[1],local,record,name)
        signed[name] = run.inverse_transform(record["actions"],stats)
    signed["increment"] = run.inverse_transform(u+data["joint_contact"].reshape(u.shape).astype(u.dtype),stats)
    check(all(np.array_equal(data["motor_"+k],v) for k,v in signed.items())
          and np.array_equal(data["positive_contact"],-data["negative_contact"])
          and np.array_equal(data["joint_actions"][:,-1],adj["first"][:,-1]), "Wrong final commands")
    issued = signed["joint"].astype(float)-signed["backward"].astype(float)
    check(not issued[:,20:].any(),"Altered last block after physical conversion")
    checks[run.PRIMARY].update(physical_sum=np.linalg.norm(issued.sum(1),axis=1).tolist(),
                               unchanged_last=int((issued[:,20:]==0).all((1,2)).sum()))
    return checks


def rows(results: dict, errors: dict, meta: dict, starts: list) -> list:
    lines = [dict(source=s,start=t,weight=meta["weight"],draw=meta["draw"],slot=i,arms={})
             for i,(s,t) in enumerate(starts)]
    for k,actual in results.items():
        first,peak,rms = replay.difference(actual,results["frozen"])
        when,magnitude,_ = replay.difference(actual,results[run.PRIMARY])
        for i,row in enumerate(lines):
            stop = int(actual["stops"][i])
            row["arms"][k] = dict(stop=stop,success=int(actual["success"][i]),
                first=int(first[i]),peak=float(peak[i]),rms=float(rms[i]),
                first_to_primary=int(when[i]),peak_to_primary=float(magnitude[i]),
                issued=digest(actual["sent"][i,:stop]),final_error=errors[k][i].tolist())
    for k in ("late","backward","contact","joint"):
        paired = "frozen" if k=="late" else k+"_only"
        diff = replay.difference(results[k],results[paired])[0]
        check(((diff==0)|(diff>25)).all(),"Feedback changed the first stage")
    first,peak,_ = replay.difference(results["positive"],results["negative"])
    for row,time,magnitude in zip(lines,first,peak,strict=True):
        row["direction"] = dict(first=int(time),peak=float(magnitude))
    return lines


@torch.no_grad()
def check_cell(model, processor, readers, scale, archive, pool, key: str, meta: dict,
               folder: Path, data: dict) -> tuple:
    old,obj,a,actor,b = run.initial(key)
    run.compare(key,data,old,obj)
    starts = data["origins"]
    check(starts==old["origins"] and len(starts)==100 and set(data["arms"])==set(run.ARMS)
          and set(data["prefixes"])==set(run.PREFIXES),"Incomplete development batch")
    rgb,goal,private,history = replay.reconstruct(run.restricted.selected(archive,starts),starts)
    baseline = base.physical.baseline(key,meta)
    stats,limit = base.checked_input(baseline,scale,history)
    check(np.array_equal(stats,old["scale"]) and limit==old["limit"] and baseline["starts"]==starts,
          "Different input history or action scales")
    views = {k:b[k] for k in old["initial"]}
    direct,vision = patch.vision.verify(model,processor,scale,rgb,goal,history,old["call"],views,
                                         readers.readers,run.previous.STAGES)
    decisions = fit.retrieve(folder/"plans.npz",data["decision"])
    checks = verify_plans(old,a,actor,b,decisions)
    check(np.array_equal(direct,decisions["motor_frozen"]),"Different nominal control")
    coefficients = base.motion.inputs()["coefficients"]
    results,errors = {},{}
    late = 0.
    for key_first,stage in data["prefixes"].items():
        issued = decisions["motor_"+key_first]
        live = fit.retrieve(folder/("after_"+key_first+".npz"),stage["after"])
        slots = live["slots"]
        calls = stage["calls"]
        check(calls[0]==old["call"] and len(calls)==1+bool(len(slots)),"Incorrect actor calls")
        seen = None
        for name,(kind,enabled) in run.ARMS.items():
            if kind!=key_first:
                continue
            item = results[name] = fit.retrieve(folder/(name+".npz"),data["arms"][name])
            images,errors[name] = patch.delivery(private,meta["draw"],pool,issued,live,item)
            if name=="frozen":
                base.physical.check_baseline(baseline,stage,dict(item,slots=slots,prefix=live["prefix"]))
            if not len(slots):
                continue
            past = issued[slots,-5:].copy()
            if seen is None:
                nominal,gap = patch.vision.verify(model,processor,scale,images,goal[slots],past,calls[1],
                    live,readers.readers,run.previous.STAGES)
                vision = max(vision,gap)
                seen = images
            check(np.array_equal(seen,images),"Different replan after shared prefix")
            gap,_ = patch.validate_plan(live,"late" if enabled else "off",past,nominal,item["plan"],
                                        coefficients,{},limit)
            late = max(late,gap)
    return rows(results,errors,meta,starts),dict(methods=checks,vision=vision,late=late)


def score(records: list) -> dict:
    ordered = sorted(records,key=lambda r:(r["weight"],r["draw"],r["slot"]))
    check(len(ordered)==1800 and all(r["arms"].keys()==run.ARMS.keys() for r in ordered),
          "Incomplete method panel")
    vs = {k:replay.paired(ordered,k,"frozen") for k in run.ARMS}
    end,early = {},{}
    for k in run.ARMS:
        end[k] = np.array([r["arms"][k]["success"] for r in ordered]).reshape(3,600)
        early[k] = end[k]*np.array([r["arms"][k]["stop"]<=25 for r in ordered]).reshape(3,600)
    def compare(a,b):
        delta = a-b
        return dict(saved=int((delta>0).sum()),lost=int((delta<0).sum()),net=int(delta.sum()),
                    weights=delta.sum(1).tolist(),contrast=replay.contrast(delta),
                    signs=flips(delta.sum(0).tolist()))
    contrasts = {}
    for name in run.ARMS:
        info = replay.paired(ordered,name,run.PRIMARY)
        tag = compare(end[run.PRIMARY],end[name])
        check(tag["net"]==info["harmed"]-info["rescued"], "Action/result mismatch")
        first,peak = (np.asarray([r["arms"][name][key] for r in ordered]).reshape(3,600)
                      for key in ("first_to_primary","peak_to_primary"))
        contrasts[name] = dict(**tag,changed=info["changed"],above=info["above_1e_minus4"],
            timing=info["first_step"],early=compare(early[run.PRIMARY],early[name]),
            sensitivity=statistics.flips_by_action(end[run.PRIMARY]-end[name],first,peak))
    first,peak = (np.asarray([r["direction"][k] for r in ordered]).reshape(3,600) for k in ("first","peak"))
    match = dict(**compare(end["positive"],end["negative"]), changed=int((first>0).sum()),
        above=int((peak>1.e-4).sum()), sensitivity=statistics.flips_by_action(end["positive"]-end["negative"],first,peak))
    return dict(vs_direct=vs,primary_minus=contrasts,matched_direction=match,
                late_effect=compare(end["joint"],end["joint_only"]))


def complete(groups: dict) -> dict:
    check(set(groups)==set(base.physical.PANELS) and
          len({row["source"] for rows in groups.values() for row in rows})==1200,"Source overlap")
    summary = {p:score(rows) for p,rows in groups.items()}
    def family(names):
        return holm({p+"/"+k:t["primary_minus"][k]["signs"]["p"]
                     for p,t in summary.items() for k in names})
    candidate = all(s["primary_minus"][m]["net"]>0 for s in summary.values()
                    for m in ("frozen","backward","contact"))
    return dict(summary=summary,candidate=candidate,holm=family(run.MAIN),
                extended_holm=family(run.MAIN+run.EXTRA))


def audit(args) -> None:
    gpu = run.previous.e1.bind_gpu()
    table = base.observer.frames.groups()
    spec = run.design(gpu,table)
    root,cache = run.root(args.pilot)
    receipt = root/"receipts.json"
    record = read(receipt)
    token = sha(receipt)
    check(spec==read(root/"design.json") and record["design"]==sha(root/"design.json")
          and (args.pilot or read(receipt.with_suffix(".verified.json"))==dict(record=token)),
          "Unverified plans")

    def cell(*fields):
        key = fields[-2]
        path = root/"cells"/(key+".json")
        check(record["cells"][key]==sha(path),"Modified plan receipt")
        result = check_cell(*fields,cache/key,read(path))
        print("Rebuilt joint control",key,flush=True)
        return result
    values = run.visit(args,gpu,table,cell)
    check(values.keys()==record["cells"].keys() and token==sha(receipt)
          and spec==run.design(gpu,base.observer.frames.groups()),"Study drift")
    if not args.pilot:
        groups = {k:[] for k in base.physical.PANELS}
        for key,(data,_) in values.items():
            groups[table[key]["panel"]].extend(data)
        target = root/"outcomes.json"
        run.clips.save(target,dict(receipt=token,records=groups,checks={k:v[1] for k,v in values.items()},
                                   **complete(groups)),args.verify)
        if args.verify:
            run.clips.save(target.with_suffix(".verified.json"),dict(record=sha(target)),False)
    print("Verified joint controls",len(values),len(run.ARMS),flush=True)


if __name__=="__main__":
    audit(run.options())
