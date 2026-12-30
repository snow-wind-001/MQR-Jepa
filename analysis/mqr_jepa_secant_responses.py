"""Compare prospective JEPA differences to paired native responses and native first hits.

Only this evaluator can read the physical endpoint, stop and success fields.
The fitted-model interface is restricted to images and commands.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, TRAIN, check, digest, read
from experiments import mqr_jepa_secant_images as visual

sim, source, sha = visual.physics, visual.initial, visual.sha
DIRECTIONS = (("move",1,2),("shape",3,4))
DRAWS, SEED = 10000, 176099


def norm(x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(x.astype(np.float64), axis=-1)


def cosine(x: np.ndarray,y: np.ndarray) -> np.ndarray:
    """Keep zero response in the estimand and count it separately."""
    x,y = x.astype(float),y.astype(float)
    check(x.shape==y.shape and x.ndim==2 and np.isfinite(x).all() and np.isfinite(y).all(), "Wrong vectors")
    d = norm(x)*norm(y)
    return np.divide((x*y).sum(-1),d,out=np.zeros_like(d),where=d>0.).clip(-1.,1.)


def geometry(task: str, measured: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Dimensionless native goal error. Used after prediction submission only."""
    if task=="cube":
        return norm(measured[...,:3]-goal[...,:3])/.04
    if task=="reacher":
        return np.abs(measured-goal).max(-1)/.05
    if task=="tworoom":
        return norm(measured-goal)/16.
    check(task=="pusht","Unrecognized task")
    diff = np.abs(measured[...,:5]-goal[...,:5])
    return np.maximum(norm(diff[...,:4])/20.,np.minimum(diff[...,4],2*np.pi-diff[...,4])/(np.pi/9.))


def rgb_difference(x: np.ndarray,y: np.ndarray) -> np.ndarray:
    check(x.ndim==4 and x.shape[1:]==(224,224,3) and y.shape==x.shape and x.dtype==y.dtype==np.uint8,
          "Wrong camera")
    difference = np.subtract(x,y,dtype=np.int16).reshape(len(x),224*224*3)
    return np.sqrt(np.square(difference.astype(np.float32)).mean(1,dtype=np.float64))


def choice(losses: np.ndarray, hits: np.ndarray) -> dict:
    """Three choices, in the fixed order nominal, plus, minus. All starts contribute."""
    check(losses.shape==hits.shape and hits.shape[1:]==(3,) and hits.dtype==np.bool_
          and np.isfinite(losses).all(),"Missing baseline or pair")
    y = hits.astype(int)
    idx = np.arange(len(y))
    scored = {}
    for k,selected in (("three", losses.argmin(1)),("pair",1+losses[:,1:].argmin(1))):
        effect = y[idx,selected]-y[:,0]
        scored[k] = dict(success=y[idx,selected], delta=effect, selected=selected)
    scored["better"] = y.max(1)-y[:,0]
    scored["worse"] = y[:,0]-y[:,1:].max(1)
    scored["both_win"] = y[:,1:].min(1)-y[:,0]
    scored["ties"] = (losses[:,1]==losses[:,2]).astype(int)
    return scored


def effects(choice_rows: dict, hits: np.ndarray, stops: np.ndarray) -> dict:
    result = {}
    for k in ("three","pair"):
        metrics = choice_rows[k]
        d = metrics["delta"]
        i = np.arange(len(d))
        selected = metrics["selected"]
        common = hits[:,0] & hits[i,selected]
        time = (stops[i,selected]-stops[:,0])[common]
        result[k] = dict(success=int(metrics["success"].sum()), saved=int((d>0).sum()), lost=int((d<0).sum()),
                         chosen=np.bincount(selected,minlength=3).tolist(), jointly_hit=len(time),
                         earlier=int((time<0).sum()), simultaneous=int((time==0).sum()), later=int((time>0).sum()))
    return dict(**result, oracle_add=int(choice_rows["better"].sum()),
                both_worse=int((choice_rows["worse"]>0).sum()),
                both_better=int((choice_rows["both_win"]>0).sum()),ties=int(choice_rows["ties"].sum()))


def volume(data: np.ndarray) -> list:
    """Eigenvalues of the empirical second moment, in descending order."""
    x = data.reshape(len(data),-1).astype(float)
    return np.linalg.eigvalsh(x.T@x/len(x))[::-1].tolist()


def audit_coverage(valid: np.ndarray) -> dict:
    """Include endpoints reached exactly on the response time."""
    check(valid.ndim==2 and valid.shape[1]==3 and valid.dtype==np.bool_,"Bad exposure mask")
    direct,a,b = valid.T
    return dict(n=len(valid), common=int((a&b).sum()), complete=int((a&b&direct).sum()),
                plus_early=int((~a&b).sum()), minus_early=int((a&~b).sum()), both_early=int((~a&~b).sum()))


def readout(file,origin: list,task: str) -> tuple:
    target = {"tworoom":"proprio","pusht":"state","reacher":"qpos","cube":"privileged_block_0_pos"}[task]
    off = [int(file["ep_offset"][e])+t for e,t in origin]
    return tuple(np.stack([file[k][i+j] for i in off]) for k,j in ((target,25),("pixels",0),("pixels",25)))


def exposure(u: np.ndarray, horizon: int, valid: np.ndarray) -> dict:
    """Limit comparisons to requests actually delivered by all three arms."""
    direct, a, b = np.moveaxis(u[:,:,:horizon].astype(float),1,0)
    return dict(even=norm(a+b-2*direct).max(1), odd=norm(a-b).max(1),
                total=norm((a-b).sum(1)), total_zero=norm((a-b).sum(1))<1.e-5,
                eligible=valid.all(1))


def values(task: str, origins: list, private: tuple, plan: dict, sensors: dict, physical: dict) -> dict:
    """Return scalar diagnostics per source. Invalid slots are always excluded by a recorded mask."""
    goal,x,g = private
    check(np.array_equal(sensors["present"],physical["present"])
          and np.array_equal(sensors["target_z"],plan["goal"])
          and np.array_equal(sensors["start_z"],plan["start"]), "Changed sensor coordinates")
    hits = physical["success"]
    output = dict(restored_rgb=rgb_difference(x,physical["origin"]),
                  restored_z=norm(plan["start"]-sensors["restored_z"])/np.sqrt(192.),
                  initial_z=plan["start"], axis=plan["axis"],pattern=plan["pattern"],
                  hit=hits, stop=physical["stop"],origin=np.asarray(origins),
                  live=(np.arange(25)<physical["stop"][...,None]),
                  clamp=(physical["raw"]!=physical["effective"]).any(-1), clipped=physical["clipped"].any(-1),
                  out_of_bounds=(np.abs(physical["sent"])>1.).any(-1))
    for j,t in enumerate(sim.HORIZONS):
        for mode,a,b in DIRECTIONS:
            ids = [0,a,b]
            actual = sensors["observed_z"][:,ids,j].astype(float)
            p = plan["paths"][:,ids,t//5-1].astype(float)
            zgoal = plan["goal"][:,None].astype(float)
            z0 = plan["start"][:,None].astype(float)
            valid = sensors["present"][:,ids,j]
            scene = physical["frames"][:,ids,j]
            ctrl = physical["sent"][:,ids]
            target = geometry(task,physical["position"][:,ids,t-1],goal[:,None])
            patch = sensors["observed_spatial"][:,ids,j].astype(float)
            rgb = np.stack([rgb_difference(f,g) for f in scene.transpose(1,0,2,3,4)],1)
            d = dict(valid=valid,steps=physical["inner"][:,ids,:t].sum(2),
                     goal_phys=target,goal_pixels=rgb,goal_observed=norm(actual-zgoal)**2/192,
                     goal_pred=norm(p-zgoal)**2/192,visible_diff=rgb_difference(scene[:,1],scene[:,2]),
                     patch=norm(patch[:,1]-patch[:,2])/np.sqrt(192.),
                     cls=norm(sensors["observed_cls"][:,a,j]-sensors["observed_cls"][:,b,j])/np.sqrt(192.),
                     raw=exposure(ctrl,t,valid), effective=exposure(physical["effective"][:,ids],t,valid),
                     paired_hits=hits[:,ids], paired_stops=physical["stop"][:,ids],
                     current=norm(actual-z0)**2/192, aligned=norm(actual-p)**2/192,
                     mismatched=norm(actual-p[:,[0,2,1]])**2/192)
            dp = p[:,1]-p[:,2]
            dz = actual[:,1]-actual[:,2]
            d.update(predicted=norm(dp), response=norm(dz), cosine=cosine(dp,dz),
                     pred_even=norm(p[:,1]+p[:,2]-2*p[:,0]), even=norm(actual[:,1]+actual[:,2]-2*actual[:,0]),
                     delta_mse=norm(dp-dz)**2/192)
            label = mode+"_"+str(t)+"_"
            for key,item in d.items():
                if isinstance(item,dict):
                    for name,v in item.items():
                        output[label+key+"_"+name] = v
                else:
                    output[label+key] = item
    check(all(np.isfinite(v).all() for v in output.values()),"Invalid physical comparison")
    return output


def average(x: np.ndarray) -> float | None:
    return float(x.mean()) if x.size else None


def rank_direction(pred: np.ndarray, truth: np.ndarray) -> dict:
    """Report both tie rates, agreement on informative pairs and chance credit on predicted ties."""
    lhs = np.sign(pred[:,2]-pred[:,1])
    rhs = np.sign(truth[:,2]-truth[:,1])
    eligible = rhs != 0.
    return dict(n=len(lhs), informative=int(eligible.sum()), predicted_ties=int((lhs==0).sum()),
                agreement=average((1.+lhs[eligible]*rhs[eligible])*.5))


def ratio(a: np.ndarray,b: np.ndarray) -> float | None:
    return float(a.sum()/b.sum()) if len(b) and b.sum()>0 else None


def summarize(d: dict) -> dict:
    valid = d["valid"]
    mask = valid[:,1:].all(1)
    triple = valid.all(1)
    matched = mask & (d["steps"][:,1]==d["steps"][:,2])
    coverage = audit_coverage(valid)
    counts = {}
    for k in ("response","predicted","patch","visible_diff","cls"):
        v = d[k][mask]
        counts[k] = dict(mean=average(v),mean_square=average(v**2),zero=int((v==0).sum()))
    action = {}
    for kind in ("raw","effective"):
        data = {k:d[kind+"_"+k] for k in ("even","odd","total","total_zero")}
        action[kind] = dict(n=int(triple.sum()), mean={k:average(x[triple]) for k,x in data.items()},
                            unexcited=int((data["odd"][triple]==0.).sum()))
    truth = {k:rank_direction(d["goal_pred"][mask],d["goal_"+k][mask]) for k in ("observed","phys","pixels")}
    errors = {k:average(d[k][mask,1:]) for k in ("aligned","current","mismatched")}
    return dict(coverage=coverage, distances=counts, cosine=average(d["cosine"][mask]),
                cos_matched=average(d["cosine"][matched]),matched_inner=int(matched.sum()),
                cos_nonzero=average(d["cosine"][mask&(d["predicted"]>0)&(d["response"]>0)]),
                delta_mse=average(d["delta_mse"][mask]),
                gain=ratio(d["predicted"][mask],d["response"][mask]),
                asymmetry=ratio(d["even"][triple],d["response"][triple]),
                predicted_asymmetry=ratio(d["pred_even"][triple],d["predicted"][triple]),
                validation=truth, errors=errors, controls=action,
                hit=effects(choice(d["goal_pred"],d["paired_hits"]),d["paired_hits"],d["paired_stops"]))


def extract(data: dict, mode: str, t: int) -> dict:
    prefix = mode+"_"+str(t)+"_"
    return {k[len(prefix):]:v for k,v in data.items() if k.startswith(prefix)}


def bootstrap(data: dict, seed: int, draws: int=DRAWS) -> tuple[dict,np.ndarray]:
    """Preserve sign pairs, the two intervention classes, and assigned weights in each draw."""
    w = data["weight"]
    index = np.stack([np.flatnonzero(w==i) for i in TRAIN])
    check(len(np.unique(index))==len(w) and len(index[0])>0 and len(set(data["origin"][:,0]))==len(w),
          "Not independent sources within fixed weights")
    groups = [extract(data,name,15) for name,a,b in DIRECTIONS]
    keep = np.stack([m["valid"][:,1:].all(1) for m in groups],1)
    numerator = np.stack([m["cosine"] for m in groups],1)*keep
    check(np.all(keep.sum(0)>0),"No support for the primary estimand")
    result = (numerator.sum(0)/keep.sum(0)).mean()
    samples = []
    rng = np.random.default_rng(seed)
    for i in range(0,draws,100):
        b = min(draws-i,100)
        sample = np.hstack([ix[rng.integers(len(ix),size=(b,len(ix)))] for ix in index])
        count = keep[sample].sum(1)
        check((count>0).all(),"Insufficient bootstrap support")
        samples.extend((numerator[sample].sum(1)/count).mean(1))
    return dict(mean=float(result),interval=np.quantile(samples,[.025,.975]).tolist()),np.array(samples)


def overview(data: dict, n: int) -> dict:
    check(len(data["axis"])==n and len(set(data["origin"][:,0]))==n, "Wrong denominators")
    arms = {k:int(v.sum()) for k,v in zip(sim.ARMS[:-1],data["hit"].T,strict=True)}
    cells = {name:{str(t):summarize(extract(data,name,t)) for t in sim.HORIZONS} for name,a,b in DIRECTIONS}
    shared = {k:v for k,v in cells["move"]["5"].items() if k!="hit"}
    check(shared=={k:v for k,v in cells["shape"]["5"].items() if k!="hit"},
          "Matched first five commands should have the same responses")
    cells["shape"]["5"] = dict(same_prefix="move/5",hit=cells["shape"]["5"]["hit"])
    return dict(n=n, success=arms, cells=cells, camera=dict(rgb=average(data["restored_rgb"]),
                restored_z=average(data["restored_z"]),exact=int((data["restored_rgb"]==0).sum())),
                axis_spectrum=volume(data["axis"]),pattern_spectrum=volume(data["pattern"]),
                steps=int(data["live"].sum()),motor_limits=int(data["clamp"].sum()),
                workspace_limits=int(data["clipped"].sum()), issued_past_one=int(data["out_of_bounds"].sum()))


def records(args) -> tuple:
    src, cache, book, _, raw, trajectories = visual.context(args)
    version, folder = visual.roots(args)
    input_path = version/"submitted.json"
    locked = read(input_path)
    check(read(version/"design.json")==visual.design(args) and locked["design"]==sha(version/"design.json")
          and read(version/"audit.json")["submitted"]==sha(input_path),"Unbound observation audit")
    if not args.pilot:
        for k in ("submitted","audit"):
            check(read(version/(k+".verified.json"))==dict(record=sha(version/(k+".json"))),
                  "Missing camera receipt")
    context = dict(visual=sha(input_path), audit=sha(version/"audit.json"),
                   evaluator=sha(Path(__file__)), tests=sha(ROOT/"test_mqr_jepa_secant_responses.py"),
                   origins=src["origins"],weights=src["weights"])
    return context, src, cache, book, raw, trajectories, folder, locked


def unpack(path: Path, expected: dict) -> dict:
    with np.load(path,allow_pickle=False) as f:
        rows = {k:f[k] for k in f.files}
    check({k:digest(v) for k,v in rows.items()}==expected,"Unsigned sensor or telemetry array")
    return rows


def rebuild_primary(prediction: np.ndarray, actual: np.ndarray, stop: np.ndarray) -> list:
    """Independent per-source scalar products at t15 using raw stop times and original vectors."""
    rows = []
    for i in range(len(stop)):
        row = []
        for a,b in ((1,2),(3,4)):
            status = (int(stop[i,a]<15),int(stop[i,b]<15))
            value = None
            if status==(0,0):
                dp = prediction[i,a,2].astype(float)-prediction[i,b,2]
                dz = actual[i,a,1].astype(float)-actual[i,b,1]
                length = float((dp@dp)*(dz@dz))**.5
                value = float(dp@dz)/length if length else 0.
            row.append((status,value))
        rows.append(row)
    return rows


def validate_primary(summary: dict, rows: list) -> dict:
    result = {}
    for j,k in enumerate(("move","shape")):
        entry = summary["cells"][k]["15"]
        counts = {label:sum(x[j][0]==status for x in rows) for label,status in (
            ("plus_early",(1,0)),("minus_early",(0,1)),("both_early",(1,1)),("common",(0,0)))}
        valid = [x[j][1] for x in rows if x[j][1] is not None]
        mu = sum(valid)/len(valid) if valid else None
        check(all(entry["coverage"][label]==n for label,n in counts.items())
              and ((mu is None and entry["cosine"] is None) or
                   (mu is not None and abs(mu-entry["cosine"])<1.e-12)), "t15 check failed")
        result[k] = dict(coverage=counts,cosine=mu)
    return result


def evaluate(args) -> None:
    import h5py
    import hdf5plugin  # noqa: F401

    spec,cfg,cache,book,raw,physical,folder,images = records(args)
    root = visual.roots(args)[0]
    output = folder
    if args.pilot:
        root = output = root/"paired_times2"
    sim.save(root/"evaluation.json",spec,args.verify)
    batches, independent = [], []
    with h5py.File(source.HOME/"datasets"/(TASKS[args.task]+".h5"),"r",swmr=True,rdcc_nbytes=64*2**20) as f:
        for key,w,s in source.batches(bool(args.pilot)):
            observed = unpack(folder/(key+".npz"), images["batches"][key])
            physics = unpack(raw/(key+".npz"),physical["batches"][key]["arrays"])
            plans = source.load(cache,key,book["batches"][key])
            starts = cfg["origins"][s]
            private = readout(f,starts,args.task)
            check(digest(private[1])==book["batches"][key]["log"]["pixels"]
                  and digest(private[2])==book["batches"][key]["log"]["target"],"Camera identity changed")
            diagnostics = values(args.task,starts,private,plans,observed,physics)
            independent.extend(rebuild_primary(plans["paths"],observed["observed_z"],physics["stop"]))
            diagnostics["weight"] = np.full(len(starts),w,int)
            batches.append(diagnostics)
            print("Checked visual response statistics",args.task,key,flush=True)
    rows = {k:np.concatenate([b[k] for b in batches]) for k in batches[0]}
    check(np.array_equal(rows["origin"],cfg["origins"]) and records(args)[0]==spec,"Changed origin order")
    report = dict(design=sha(root/"evaluation.json"),summary=overview(rows,len(cfg["origins"])))
    report["primary_check"] = validate_primary(report["summary"],independent)
    if not args.pilot:
        index = list(TASKS).index(args.task)
        report["primary"],samples = bootstrap(rows, SEED+index)
        report["by_weight"] = {str(w):overview({k:x[rows["weight"]==w] for k,x in rows.items()},
                                               source.COUNT//3) for w in TRAIN}
        rows["resamples"] = samples
    report["arrays"] = sim.store(output/"statistics.npz",rows,args.verify)
    sim.write(root/"scores.json",report,args.verify)
    print("Verified visual response statistics",args.task,flush=True)


def aggregate(verify: bool) -> None:
    """Predeclared Mesa only. Different rendering backends are never pooled."""
    reports, samples = {}, []
    for task in TASKS:
        args = argparse.Namespace(pilot=0,task=task,nvidia=False)
        folder,cache = visual.roots(args)
        path = folder/"scores.json"
        check(read(path.with_suffix(".verified.json"))==dict(record=sha(path)) and
              read(folder/"evaluation.json")==records(args)[0], "Unverified task")
        row = read(path)
        data = unpack(cache/"statistics.npz",row["arrays"])
        current, resamples = bootstrap(data,SEED+list(TASKS).index(task))
        check(current==row["primary"] and np.array_equal(resamples,data["resamples"])
              and row["summary"]==overview(data,source.COUNT),"Incorrect per-task computation")
        reports[task] = dict(record=sha(path),**current)
        samples.append(resamples)
    draws = np.mean(samples,axis=0)
    result = dict(tasks=reports,mean=float(np.mean([x["mean"] for x in reports.values()])),
                  interval=np.quantile(draws,[.025,.975]).tolist())
    sim.write(source.OUT/"fixed_responses.json",result,verify)
    print("Verified four-task visual response summary",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task",required=True,choices=(*TASKS,"all"))
    parser.add_argument("--nvidia",action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify",action="store_true")
    modes.add_argument("--pilot",type=int,default=0)
    flags = parser.parse_args()
    if flags.task=="all":
        check(not flags.nvidia and not flags.pilot,"Aggregate the exact four-task panel")
        aggregate(flags.verify)
    else:
        evaluate(flags)
