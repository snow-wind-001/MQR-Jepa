"""Reconstruct every contact command, early stop, camera match and clustered comparison."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_feedback_reference as ref
from analysis import mqr_jepa_joint_control as controls
from analysis import mqr_jepa_region_union as masks
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read

run,fb,obj = ref.run,ref.fb,ref.obj
sha,fit,base,replay = controls.sha,controls.fit,controls.base,controls.replay


def render(job: tuple) -> dict:
    """Additional policy-invisible renders for L, only after both native submissions exist."""
    from stable_worldmodel.envs.pusht.env import PushT

    initial,goal,seed,sent,won,final,colors = job
    env = PushT()
    result = {}
    try:
        env.reset(seed=int(seed))
        env._set_state(initial)
        env._set_goal_state(goal)
        for t,a in enumerate(sent,1):
            _,_,end,trunc,_ = env.step(a)
            check(not trunc and bool(end)==(won and t==len(sent)),"Scoring camera changed the trajectory")
            if t in (30,40,50):
                binary = masks.visual(env.render().copy(),colors,"union")
                result[str(t)] = np.stack([masks.moments(x) for x in binary[:2]])
        check(np.array_equal(base.physical.snapshot(env),final),"Different final physics on scoring pass")
    finally:
        env.close()
    return result


def replay_method(private: list, draw: int, first: np.ndarray, slots: np.ndarray, prefix: np.ndarray,
                  issued: np.ndarray, item: dict, pool, reference: tuple | None) -> tuple:
    """Recheck each distinct prefix once. Every branch replays every surviving row from reset."""
    stop,won,sent = (item[k] for k in ("stops","success","sent"))
    check(np.array_equal(slots,np.flatnonzero(stop>25)) and stop.shape==won.shape==(100,)
          and np.array_equal(issued,item["plan"]) and won.dtype==np.bool_
          and sent.shape==(100,50,2) and sent.dtype==np.float32 and np.isfinite(sent).all()
          and (stop>=1).all() and (stop<=50).all() and (stop[~won]==50).all(),"Bad physical controls")
    expected = np.zeros_like(sent)
    expected[:,:25] = first
    expected[slots,25:] = issued
    expected[np.arange(50)[None]>=stop[:,None]] = 0.
    check(np.array_equal(sent,expected),"Issued a different command")
    indices = range(100) if reference is None else slots
    if reference is None:
        errors = np.zeros((100,3))
    else:
        known,prior = reference
        errors = prior.copy()
        check(all(np.array_equal(item[k][stop<=25],known[k][stop<=25])
                  for k in ("sent","stops","success","final")),"Changed early prefix")
    jobs = [(*private[i],draw+int(i),sent[i,:stop[i]],won[i]) for i in indices]
    frames = []
    for i,(path,end,residual,rgb) in zip(indices,pool.map(replay.play,jobs,chunksize=3),strict=True):
        check(np.array_equal(path,prefix[:,i]) and np.array_equal(end,item["final"][i])
              and (rgb is not None)==bool(stop[i]>25),"Different state or first hit")
        if rgb is not None:
            frames.append(rgb)
        errors[i] = residual
    return errors,np.stack(frames)


def evidence(prior: np.ndarray, post: np.ndarray, left: dict, right: dict,
             slots: np.ndarray, camera: list[dict]) -> list[dict]:
    """Use one common L trajectory, including successes exactly on the horizon."""
    anchor,yes = obj.relative(prior[slots],post[:,None])
    result = []
    for j,i in enumerate(slots):
        actual = {}
        for h in (30,40,50):
            if str(h) not in camera[j]:
                continue
            end = camera[j][str(h)][None,None]
            value,valid = obj.relative(post[j:j+1],end)
            actual[str(h)] = value[0,0] if valid[0,0] else None
        info = dict(measured={k:None if v is None else v.tolist() for k,v in actual.items()},methods={})
        for k in fb.METHODS:
            use = bool(right[k+"_available"][j])
            forecast = left[k+"_forecast"][i]
            observed = anchor[j,0]
            first = float(np.mean((forecast-observed)**2)) if yes[j,0] else None
            loss = {}
            for h,v in actual.items():
                a = (int(h)-25)//5-1
                if use and v is not None:
                    pred = right[k+"_predicted"][j,a]
                    loss[h] = float(np.mean((pred-v)**2))
            item = dict(valid=use,first=first,later=loss,fraction=float(right[k+"_gain"][j]),
                        match=float(right[k+"_multiplier"][j,-1]),
                        innovation=float(np.linalg.norm(right[k+"_error"][j])))
            info["methods"][k] = item
        result.append(info)
    return result


def audit_cell(model,nets,archive,pool,key: str,meta: dict,folder: Path,cache: Path,record: dict) -> tuple:
    old,initial,first,stats,unit = run.receipt(key)
    check(record["origins"]==old["origins"] and set(record["arms"])==set(fb.ARMS),
          "Incomplete physical batch")
    committed = {}
    for phase,fields,token in (("first",("origins","first"),"commit"),
                               ("second",("commit","second"),"decision")):
        file = folder/phase/(key+".json")
        committed.update({k:record[k] for k in fields})
        check(sha(file)==record[token] and read(file)==committed,"Broken submission order")
    left,right = (fit.retrieve(cache/key/(k+".npz"),record[k]) for k in ("first","second"))
    check(np.array_equal(first,left["issued"]),"Different anticipated requests")
    rgb,goal,private,previous = replay.reconstruct(run.joint.restricted.selected(archive,old["origins"]),
                                                  old["origins"])
    calls = old["prefixes"]["joint"]["calls"]
    check(all(digest(v)==calls[0][k] for k,v in (("rgb",rgb),("goal",goal),("issued",previous))),
          "First observations changed")
    previous_run = run.joint.CACHE/"native"/key
    prefix = fit.retrieve(previous_run/"after_joint.npz",old["prefixes"]["joint"]["after"])
    slots = prefix["slots"]
    late,nominal = right["late"],right["nominal"]
    check(len(slots)>0 and np.array_equal(nominal,run.joint.inverse_transform(prefix["commands"],stats))
          and record["arms"]["late"]==old["arms"]["joint"] and
          record["arms"]["nominal"]==old["arms"]["joint_only"],"Historical controls changed")
    coeff = base.motion.inputs()["coefficients"]
    gap,_ = controls.patch.validate_plan(prefix,"late",first[slots,-5:],nominal,late,coeff,{},unit)
    earlier = ref.dream(model,initial["start"],first,stats,left["path"])
    later = ref.dream(model,prefix["start"],late,stats,right["path"])
    check(digest(goal[slots])==calls[1]["goal"] and digest(first[slots,-5:])==calls[1]["issued"]
          and digest(prefix["commands"])==calls[1]["plan"],"History or goal was replaced")
    image,x,g = initial["cls_late"],prefix["cls_late"],prefix["goal_cls_late"]
    details = {}
    for name,spec in fb.METHODS.items():
        details[name] = ref.check_method(name,nets[spec.model],image,previous[:,-1],first,x,g,slots,
                                         left,right,earlier,later,coeff["boundary"],unit)
    values,errors = {},{}
    for name in ("late","nominal",*fb.METHODS):
        value = fit.retrieve(cache/key/(name+".npz"),record["arms"][name])
        issued = right[name if name in ("nominal","late") else name+"_issue"]
        reference = None if name=="late" else (values["late"],errors["late"])
        errors[name],frames = replay_method(private,meta["draw"],first,slots,prefix["prefix"],issued,
                                            value,pool,reference)
        check(digest(frames)==calls[1]["rgb"],"Replanning used a different image")
        values[name] = value
    primary = values["feedback"]
    baseline = values["late"]
    colors = np.array(read(base.motion.rgb.OUT/"design.json")["colors"])
    jobs = [(*private[i],meta["draw"]+int(i),baseline["sent"][i,:baseline["stops"][i]],
             baseline["success"][i],baseline["final"][i],colors) for i in slots]
    cameras = list(pool.map(render,jobs,chunksize=2))
    check(all(set(c)=={str(h) for h in (30,40,50) if h<=baseline["stops"][i]}
              for i,c in zip(slots,cameras,strict=True)),"Lost scoring frames")
    info = evidence(image,x,left,right,slots,cameras)
    records = [dict(source=e,start=t,weight=meta["weight"],slot=i,draw=meta["draw"],arms={})
               for i,(e,t) in enumerate(old["origins"])]
    for i,measure in zip(slots,info,strict=True):
        records[i]["observation"] = measure
    for name,actual in values.items():
        a,b,_ = replay.difference(actual,primary)
        c,d,_ = replay.difference(actual,baseline)
        check(((a==0)|(a>25)).all() and ((c==0)|(c>25)).all(),"Feedback before exposure")
        for i,row in enumerate(records):
            stop = int(actual["stops"][i])
            row["arms"][name] = dict(success=int(actual["success"][i]),stop=stop,
                primary_first=int(a[i]),primary_peak=float(b[i]),late_first=int(c[i]),late_peak=float(d[i]),
                issued=digest(actual["sent"][i,:stop]),final_error=errors[name][i].tolist())
    return records,dict(earlier_late=gap,methods=details)


def summarize(rows: list) -> dict:
    ordered = sorted(rows,key=lambda r:(r["weight"],r["source"]))
    first = [(r["source"],r["start"],r["draw"],r["slot"]) for r in ordered[:600]]
    check(len(set(x[0] for x in first))==600 and [(r["weight"],r["source"],r["start"],r["draw"],r["slot"])
          for r in ordered]==[(w,*x) for w in TRAIN for x in first],"Mismatched source groups")
    enter = np.array(["observation" in r for r in ordered])
    short = np.array([r["start"]<5 for r in ordered])
    success = {k:np.array([r["arms"][k]["success"] for r in ordered]) for k in fb.ARMS}
    out = {}
    for name,y in success.items():
        entries = [r["arms"][name] for r in ordered]
        z = dict(success=int(y.sum()),late_success=int(y[enter].sum()),success_by_weight=y.reshape(3,600).sum(1).tolist())
        for ref_name,key in (("feedback","primary"),("late","late")):
            delta = y-success[ref_name]
            matrix = delta.reshape(3,600)
            z[key] = dict(saved=int((delta>0).sum()),lost=int((delta<0).sum()),net=int(delta.sum()),
                weights=matrix.sum(1).tolist(),short=int(delta[short].sum()),
                changed=sum(a[key+"_first"]>0 for a in entries),above=sum(a[key+"_peak"]>1.e-4 for a in entries),
                paired=replay.contrast(matrix),signs=controls.flips(matrix.sum(0).tolist()))
        out[name] = z
    observed = [r["observation"] for r in ordered if "observation" in r]
    for name in fb.METHODS:
        items = [obs["methods"][name] for obs in observed]
        terminal = [v["match"] for v in items if v["valid"]]
        earlier = [v["first"] for v in items if v["first"] is not None]
        later = {}
        for h in ("30","40","50"):
            xs = [v["later"][h] for v in items if h in v["later"]]
            later[h] = dict(issued=sum(h in obs["measured"] for obs in observed),
                            usable=len(xs),error=float(np.mean(xs)) if xs else None)
        out[name]["response"] = dict(before=float(np.mean(earlier)),rows=len(earlier),later=later,
                eligible=len(terminal),similarity=np.quantile(terminal,[.1,.5,.9]).tolist(),
                blocked=sum(x["valid"] and x["fraction"]==0. for x in items),
                limited=sum(0.<x["fraction"]<1. for x in items))
    return dict(total=len(ordered),early=int((~enter).sum()),late=int(enter.sum()),
                short=int(short.sum()),methods=out)


def compare(records: dict) -> dict:
    check(len({r["source"] for rows in records.values() for r in rows})==1200,"Shared development sources")
    panels = {p:summarize(rows) for p,rows in records.items()}
    check({p:x["late"] for p,x in panels.items()}==dict(validation=389,replication=385),
          "Different second-stage population")
    pvals = {p+"/"+k:x["methods"][k]["primary"]["signs"]["p"] for p,x in panels.items() for k in fb.MAIN}
    check(len(pvals)==20,"Incomplete family")
    return dict(panels=panels,holm=controls.holm(pvals))


def audit(args) -> None:
    spec = run.design(args.pilot)
    root,cache = run.roots(args.pilot)
    source = root/"receipts.json"
    submission = read(source)
    check(read(root/"design.json")==spec and submission["design"]==sha(root/"design.json")
          and (args.pilot or read(source.with_suffix(".verified.json"))==dict(record=sha(source))),
          "Missing or changed submission")

    def callback(*inputs):
        key = inputs[-2]
        path = root/"cells"/(key+".json")
        check(sha(path)==submission["cells"][key],"Unverified cell")
        out = audit_cell(*inputs,root,cache,read(path))
        print("Reconstructed contact feedback",key,flush=True)
        return out

    checked = run.visit(args,False,callback)
    check(spec==run.design(args.pilot) and read(source)==submission and
          checked.keys()==submission["cells"].keys(),"Changed study")
    if not args.pilot:
        table = run.selected(0)
        records = {k:[] for k in base.physical.PANELS}
        for key,(rows,_) in checked.items():
            records[table[key]["panel"]].extend(rows)
        out = dict(receipt=sha(source),records=records,**compare(records),
                   checks={k:item[1] for k,item in checked.items()})
        run.seal(root/"outcomes.json",out,args.verify)
    print("Verified contact feedback audit",len(checked),len(fb.ARMS),flush=True)


if __name__=="__main__":
    audit(run.options())
