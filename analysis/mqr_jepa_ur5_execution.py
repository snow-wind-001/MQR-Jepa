"""Rebuild the command transform by convolution, and refit all previous UR5 rows."""
from __future__ import annotations

import gc
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.linalg import solve_triangular

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_compact_recording as compact
from analysis import mqr_jepa_ur5_horizons as physical
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_ur5_execution as run

source, fit, sha, legacy = run.source, run.fit, run.sha, compact.legacy
KEYS = {"direct":"multi_static", "ring":"multi_ring3_anchor", "motor_fixed":"multi_ring3_anchor",
        "one":"one_ring3_anchor", "recent1":"multi_recent1", "recent3":"multi_recent3",
        "ring1":"multi_ring1_anchor", "ema":"multi_ema", "joint":"multi_ring3"}
SAME = (*KEYS, "visual_fixed", "reset", "swap")
POLICY = (*KEYS, "history_only", "target_only")
FORWARD = (*KEYS, "commands_only", "world_only", "no_predictor")
TIMES = (5,15,25)


def difference(x, y) -> float:
    check(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), "Missing or invalid rows")
    return float(abs(x-y).max(initial=0.))


class Convolution:
    """The 100x100 command matrix acts on the right. No shared recurrence or inverse."""
    def __init__(self, kind: str, w: np.ndarray):
        # Two single-axis impulses identify every subsequent row by time invariance.
        signal = np.zeros((2,50,2))
        signal[:,0] = np.eye(2)
        impulse = []
        for x in signal:
            states = physical.context(x,kind)
            disp = np.column_stack((x,np.diff(states,axis=0)))@w
            impulse.append(np.linalg.solve(w[:2].T,disp.T).T.flatten())
        top = np.stack(impulse)
        self.full = np.vstack([np.roll(top,2*j,axis=1) for j in range(50)])
        self.full[np.tril_indices(100,-2)] = 0.
        self.full[np.arange(2,100,2),np.arange(1,99,2)] = 0.
        # A two-axis request at t cannot alter t-1. At t, both axes are coupled.
        self.future = self.full[50:,50:]
        a,b,c = [np.linalg.svd(m,compute_uv=False) for m in (w[:2],top[:,:2],self.future)]
        check(min(a[-1],b[-1],c[-1]) > 0, "Rank-deficient response")
        self.info = dict(steady_min=float(a[-1]), direct_min=float(b[-1]), horizon_min=float(c[-1]),
                         inverse_gain=float(1./c[-1]), amplification=float(c[0]))

    def past(self, x: np.ndarray) -> np.ndarray:
        return (x.reshape(len(x),50)@self.future).reshape(x.shape)

    def effect(self, past: np.ndarray, mode: str) -> np.ndarray:
        x = past.copy()
        if mode == "reset":
            x[:] = 0.
        if mode == "swap":
            x[:,[-1,-2]] = x[:,[-2,-1]]
        return x.reshape(len(x),50)@self.full[:50,50:]

    def transform(self, past: np.ndarray, u: np.ndarray, mode: str = "") -> np.ndarray:
        motion = u.reshape(len(u),50)@self.future+self.effect(past,mode)
        return motion.reshape(len(u),25,2)

    def inverse(self, past: np.ndarray, motion: np.ndarray, mode: str = "") -> np.ndarray:
        b = motion.reshape(len(past),50)-self.effect(past,mode)
        return np.linalg.solve(self.future.T,b.T).T.reshape(len(past),25,2)


def models(book: dict, pilot: bool) -> tuple:
    # Reload only the pre-update matrices of the original sealed response experiment.
    results, hashes = {}, {}
    checks = read(source.sensors.OUT/"submitted.json")
    for step in range(80,84 if pilot else 136,4):
        path = source.sensors.OUT/f"batch-{step}.json"
        check(checks["blocks"][str(step)]["commit"] == sha(path),"Unverified motion batch")
        entries, signs = {}, {}
        with np.load(source.sensors.CACHE/"live"/f"{step}.npz", allow_pickle=False) as original:
            for name,key in KEYS.items():
                if name == "motor_fixed" and step > 80:
                    entries[name],signs[name] = results[80]["ring"],hashes[80]["ring"]
                    continue
                w = original[key]
                signs[name] = digest(w)
                check(signs[name] == read(path)["arrays"][key] == book[str(step)][key] and
                      (step == 80 or signs[name] == checks["blocks"][str(step-4)]["next"][key]),
                      "Inconsistent command history")
                entries[name] = Convolution(key.split("_")[1],w)
        results[step],hashes[step] = entries,signs
    return results,hashes


@torch.no_grad()
def imagine(model, pictures: np.ndarray, before: np.ndarray, after: np.ndarray, stats: np.ndarray) -> np.ndarray:
    """Explicit past two blocks and ordered three-image windows, starting at t = 15."""
    device = next(model.parameters()).device
    raw = np.concatenate((before[:,-10:],after),1)
    commands = ((raw-stats[0])/stats[1]).reshape(len(raw),7,10)
    out = []
    for i in range(0,len(raw),32):
        x = torch.tensor(commands[i:i+32],dtype=torch.float32,device=device)
        frames = list(torch.tensor(pictures[i:i+32],dtype=torch.float32,device=device).unbind(1))
        for j in range(5):
            u = model.action_encoder(x[:,j:j+3].contiguous())
            z = torch.stack(frames[-3:],1)
            hidden = model.predictor(z,u)
            prediction = model.pred_proj(hidden.flatten(0,1)).reshape_as(z)
            frames.append(prediction[:,2])
        out.append(torch.stack(frames[3:],1).cpu().numpy().astype(float))
    return np.concatenate(out)


class PrefixFit:
    """Full-prefix CPU solve on independent Nyström coordinates."""
    def __init__(self, parts: tuple, target: np.ndarray):
        self.fields = parts
        self.center = target.mean(0)
        self.y = target-self.center
        x = self.features(parts)
        n = np.random.default_rng(49031).permutation(len(x))[:256]
        self.atoms = x[n]
        self.lower = np.linalg.cholesky(legacy.covariance(self.atoms,self.atoms)+1.e-6*np.eye(256))
        self.x = self.phi(parts)
        self.initial = self.coef()

    def features(self, data: tuple) -> np.ndarray:
        return np.column_stack([legacy.scale(x,s) for x,s in zip(data,self.fields,strict=True)])/np.sqrt(len(data))

    def phi(self, parts: tuple) -> np.ndarray:
        k = legacy.covariance(self.features(parts),self.atoms)
        return solve_triangular(self.lower,k.T,lower=True).T

    def coef(self) -> np.ndarray:
        return np.linalg.solve(self.x.T@self.x+.05*np.eye(256),self.x.T@self.y)

    def replay(self, parts: tuple, y: np.ndarray, controls: dict) -> dict:
        matrix = self.phi(parts)
        w = self.coef()
        result = dict(live=matrix@w+self.center, frozen=matrix@self.initial+self.center)
        for k, alt in controls.items():
            result[k] = self.phi(alt)@w+self.center
        self.x = np.vstack((self.x,matrix))
        self.y = np.vstack((self.y,y-self.center))
        return result


def forward_input(now: np.ndarray, cmd: np.ndarray, forecast: np.ndarray, h: int, include: bool) -> tuple:
    x = cmd[:,:h]
    parts = (now,forecast[:,h//5-1]-now) if include else (now,)
    return parts+(np.add.reduce(x,axis=1),x.reshape(len(x),-1))


def expected_commands(operator: dict, past: np.ndarray, future: np.ndarray, ids: np.ndarray,
                      initial: bool) -> tuple:
    previous = {k:m.past(past) for k,m in operator.items()}
    after = {k:m.transform(past,future) for k,m in operator.items()}
    if not initial:
        group = np.unique(ids,return_counts=True)[1].max()
        check((ids != np.roll(ids,group)).all(),"Within-episode substitution")
        for k in ("swap","reset","wrong"):
            previous[k] = previous["ring"]
            given = np.roll(future,group,axis=0) if k == "wrong" else future
            after[k] = operator["ring"].transform(past,given,k)
    return previous,after


def controller(operator: dict, past: np.ndarray, prev: dict, u: np.ndarray, now: np.ndarray,
               goal: np.ndarray, cap: float, fits: dict, actual: dict) -> float:
    maximum = np.max(np.linalg.norm(u,axis=2),axis=1)
    limited = u/np.maximum(1.,maximum/cap)[:,None,None]
    gap = 0.
    for name in POLICY:
        k = {"history_only":"ring","target_only":"direct"}.get(name,name)
        memory = prev[k]
        parts = (now,goal,goal-now,memory[:,-5:].reshape(len(now),10),memory[:,-1])
        physical_name = {"history_only":"direct","target_only":"ring"}.get(name,name)
        transform = operator[physical_name]
        label = transform.transform(past,limited).reshape(len(now),50)
        if not actual:
            fits[name] = PrefixFit(parts,label)
        else:
            estimates = fits[name].replay(parts,label,{})
            gap = max(gap,difference(transform.inverse(past,estimates["live"]),actual[name]))
            if name == "ring":
                for action in ("reset","swap","visual_fixed"):
                    v = estimates["frozen" if action == "visual_fixed" else "live"]
                    gap = max(gap,difference(transform.inverse(past,v,action),actual[action]))
    return gap


def vision(now: np.ndarray, given: dict, rolled: dict, seen: np.ndarray,
           fits: dict, values: dict) -> float:
    gap = 0.
    for h in TIMES:
        def inputs(name):
            motor = {"world_only":"direct","commands_only":"ring","no_predictor":"ring"}.get(name,name)
            mode = {"world_only":"ring","commands_only":"direct","no_predictor":"ring"}.get(name,name)
            return forward_input(now,given[motor],rolled[mode],h,name != "no_predictor")
        y = seen[:,h//5-1]-now
        for name in FORWARD:
            label = f"f{h}_{name}"
            parts = inputs(name)
            if not values:
                fits[label] = PrefixFit(parts,y)
                continue
            extra = {k:inputs(k) for k in ("swap","reset","wrong")} if name == "ring" else {}
            expected = fits[label].replay(parts,y,extra)
            gap = max(gap,difference(values[label],now+expected["live"]))
            if name == "ring":
                for k in (*extra,"visual_fixed"):
                    alternative = expected["frozen" if k == "visual_fixed" else k]
                    gap = max(gap,difference(values[f"f{h}_{k}"],now+alternative))
    return gap

def retrieve(root: Path, cache: Path, label: str, batch: str, record: dict) -> tuple:
    packed = {}
    for stage, fields in (("policy",["before","weights","batch","origins","policy"]),
                          ("real",["policy_commit","motion","real"]),("wrong",["real_commit","wrong"])):
        packed.update({key:record[key] for key in fields})
        file = root/label/f"{batch}-{stage}.json"
        check(sha(file) == record[stage+"_commit"] and read(file) == packed,
              "Broken order of data disclosures")
    def read_array(name):
        return fit.retrieve(cache/label/f"{batch}-{name}.npz",record[name])
    suggestions = read_array("policy")
    motion = read_array("motion")
    values = {**read_array("real"),**read_array("wrong")}
    paths = {key:values.pop(key) for key in (*KEYS,"swap","reset","wrong")}
    check(set(values) == {f"f{h}_{key}" for h in TIMES for key in (*SAME,"wrong","no_predictor",
                                                               "world_only","commands_only")}
          and set(suggestions) == set((*SAME,"history_only","target_only")),
          "Missing proposal or forecast")
    return suggestions,values,paths,motion


def baseline(label: str, output: dict) -> dict:
    book = read(source.prior.OUT/"submitted.json")["cells"][label]
    error = {}
    for task in ("policy","f5","f15","f25"):
        expected = book[task]["arrays"]["none"]
        archive = source.prior.CACHE/"native"/f"{label}-{task}.npz"
        with np.load(archive,allow_pickle=False) as f:
            target = f["none"]
        check(digest(target) == expected, "Previous control was altered")
        current = output["direct" if task == "policy" else task+"_direct"]
        error[task] = difference(current.reshape(target.shape), target)
    check(max(error.values()) <= 1.e-8, "Previous readout discrepancy "+str(error))
    return error


def check_panel(model, data: dict, stats: np.ndarray, cache: Path, root: Path, label: str,
                ops: dict, weights: dict, inputs: dict, record: dict, pilot: bool) -> tuple:
    start,stop = inputs["start"],inputs["stop"]
    ids = data["starts"][:,0]
    train = np.flatnonzero(ids < start)
    need = data["raw"][train,25:]
    amplitude = np.linalg.norm(need,axis=2).max(1)
    med = np.median(amplitude)
    limit = med+6*1.4826*np.median(abs(amplitude-med))
    info = inputs["panels"][label]
    check(np.array_equal(stats,info["stats"]) and len(train) == record["rows"]
          and abs(record["cap"]-limit)<1.e-12 and record["weights"] == weights[80],
          "Wrong control normalization")
    idx = list(range(start,stop,4))
    check(set(record["blocks"]) == set(map(str,idx)), "Missing time block")
    proposals,forecasts,out = {},{},{}
    gaps = dict(commands=0.,world=0.,visual=0.,motion=0.,direct=0.)
    peak = {}
    count = 0
    for step,i in enumerate([None,*idx],-1):
        initial = i is None
        version = 80 if pilot or initial else i
        batch = "support" if initial else str(i)
        select = train if initial else np.flatnonzero((ids >= i)&(ids < i+4))
        origin = data["starts"][select]
        frames = data["z"][select,3:6].astype(float)
        now = frames[:,-1]
        target = data["z"][select,6:].astype(float)
        prev,u = np.split(data["raw"][select],2,1)
        operator = ops[version]
        before,after = expected_commands(operator,prev,u,ids[select],initial)
        # Independently compare the staged files to the factual archive.
        expected = dict(prefix=dict(past=prev,frames=data["z"][select,3:6],starts=origin),
                        goal=dict(goal=data["z"][select,10]),given=dict(u=u),
                        observed=dict(seen=data["z"][select,6:]))
        for field,arrays in expected.items():
            submitted = fit.retrieve(cache/"inputs"/label/f"{batch}-{field}.npz",info["blocks"][batch][field])
            check(submitted.keys() == arrays.keys() and all(np.array_equal(arrays[k],v)
                  for k,v in submitted.items()), "Mismatched input split")
        commands, visual = {}, {}
        if initial:
            paths = fit.retrieve(cache/label/"support.npz",record["support"])
            check(set(paths) == set(KEYS),"Incomplete support")
        else:
            log = record["blocks"][batch]
            check(log["before"] == count and log["origins"] == digest(origin)
                  and log["batch"] == step and log["weights"] == weights[version],
                  "Out-of-order proposals")
            commands,visual,paths,motion = retrieve(root,cache,label,batch,log)
            motion_ref = {**{"past_"+k:x for k,x in before.items() if k != "wrong"},
                          **{"future_"+k:x for k,x in after.items() if k != "wrong"}}
            check(set(motion) == set(motion_ref), "Missing initial-state transforms")
            gaps["motion"] = max(gaps["motion"],*(difference(motion[k],v) for k,v in motion_ref.items()))
            for k,x in commands.items():
                norm = np.linalg.norm(x,axis=2)
                p = peak.setdefault(k,dict(maximum=0.,above=0,support_peak=float(amplitude.max()),
                                           robust_limit=float(limit),outside=0))
                p["maximum"] = max(p["maximum"],float(norm.max()))
                p["above"] += int((norm>limit).sum())
                p["outside"] += int((norm>amplitude.max()).sum())
            for k,x in dict(commands,**visual).items():
                out.setdefault(k,[]).append(x)
            # These are already committed forecasts, before any learned output mapping.
            for k,x in paths.items():
                out.setdefault("raw_"+k,[]).append(x)
        gaps["commands"] = max(gaps["commands"],controller(operator,prev,before,u,now,target[:,4],
                                                            limit,proposals,commands))
        for key,x in paths.items():
            predicted = imagine(model,frames,before[key],after[key],stats)
            gaps["world"] = max(gaps["world"],difference(predicted,x))
        gaps["direct"] = max(gaps["direct"],difference(paths["direct"],data["context"][select]))
        gaps["visual"] = max(gaps["visual"],vision(now,after,paths,target,forecasts,visual))
        count += len(select)
        check(max(gaps["world"],gaps["direct"]) <= 2.e-5 and gaps["commands"] <= 1.e-10
              and gaps["motion"] <= 1.e-10 and gaps["visual"] <= 1.e-8, "Independent gaps "+str(gaps))
        print("Audited command and camera transfer",label,batch,flush=True)
    check(count == len(ids) and len(proposals) == len(POLICY) and len(forecasts) == 3*len(FORWARD),
          "Incomplete full refit")
    values = {k:np.concatenate(v) for k,v in out.items()}
    old = {} if pilot else baseline(label,values)
    return dict(gaps=gaps,prior=old,peak=peak),values


def losses(data: dict, values: dict) -> dict:
    active = data["starts"][:,0] >= 80
    ids = data["starts"][active,0]
    check(np.array_equal(np.unique(ids),np.arange(80,136)) and len(ids) == 351,"Incomplete stream")
    def average(x):
        return [float(x[ids == i].mean()) for i in range(80,136)]
    actions, predictions, changes, raw = {}, {}, {}, {}
    truth = data["raw"][active,25:]
    for key,v in values.items():
        if key.startswith("raw_"):
            check(v.shape == (len(ids),5,192) and np.isfinite(v).all(), "Incomplete JEPA rollout")
            raw[key[4:]] = {str(h):average((v[:,h//5-1].astype(float) -
                data["z"][active,5+h//5].astype(float))**2) for h in TIMES}
        elif key.startswith("f") and key.split("_")[0] in ("f5","f15","f25"):
            name = key.split("_",1)[1]
            h = int(key[1:].split("_")[0])
            target = data["z"][active,5+h//5].astype(float)
            predictions.setdefault(name,{})[str(h)] = average(np.square(v-target))
        else:
            actions[key] = v
    metrics = {}
    for key, v in dict(actions,zero=np.zeros_like(truth)).items():
        diff = np.square(v-truth)
        metrics[key] = dict(all=average(diff),first=average(diff[:,0]),first5=average(diff[:,:5]),
                            last5=average(diff[:,-5:]))
        if key != "zero":
            changes[key] = int((np.max(abs(v-actions["direct"]),axis=(1,2))>1.e-12).sum())
    for h in TIMES:
        current = data["z"][active,5].astype(float)
        future = data["z"][active,5+h//5].astype(float)
        predictions.setdefault("hold",{})[str(h)] = average((current-future)**2)
    check(set(raw) == {*KEYS,"swap","reset","wrong"}, "Missing unmodified world predictions")
    return dict(visual=predictions,raw={**raw,"hold":predictions["hold"]},policy=metrics,changed=changes)


def summarize(panels: list[dict]) -> dict:
    """Bootstrap the same time blocks across weights and cameras, after episode averaging."""
    result = {}
    sampled = np.random.default_rng(73633).integers(14,size=(10000,14))
    for mode, key in (("policy","all"),("visual","25"),("raw","25")):
        errors = {name:{k:np.mean([p[mode][name][k] for p in panels],axis=0) for k in fields}
                  for name,fields in panels[0][mode].items()}
        def subset(sl):
            return {name:{k:float(v[sl].mean()/(errors["zero"][k][sl].mean() if mode == "policy" else 1.))
                          for k,v in row.items()} for name,row in errors.items()}
        reference = errors["zero"][key] if mode=="policy" else np.ones(56)
        denominator = reference.reshape(14,4).mean(1)[sampled].mean(1)
        comparisons = {}
        for primary in (("ring","joint","world_only") if mode == "visual" else ("ring","joint")):
            pairs = {}
            for name, row in errors.items():
                x = row[key]-errors[primary][key]
                estimate = x.reshape(14,4).mean(1)[sampled].mean(1)/denominator
                pairs[name] = dict(gain=float(x.mean()/reference.mean()),interval=np.quantile(
                    estimate,[.025,.975]).tolist(),improved=int((x>0.).sum()),worse=int((x<0.).sum()))
            comparisons[primary] = pairs
        result[mode] = dict(stream=subset(slice(None)),original=subset(slice(-14,None)),
                            relative_gain=comparisons)
    return result


@torch.inference_mode()
def audit(args) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    spec, inputs, root, cache = run.design(gpu,args.pilot)
    submitted = root/"submitted.json"
    record = read(submitted) if args.pilot else run.receipt.verified(submitted)
    check(spec == read(root/"design.json") and record["design"] == sha(root/"design.json")
          and set(record["panels"]) == set(inputs["panels"]),"Wrong input manifest")
    operators,weights = models(inputs["heads"],args.pilot)
    start,stop,seeds,views = source.parameters(args.pilot)
    archive,_ = source.prior.inventory(args.pilot)
    inventory = read(fit.tokens.OUT)["weights"]
    details, panels = {}, {}
    with sdpa_kernel_context("math"):
        for w in seeds:
            net = fit.checkpoint(w,inventory[str(w)])
            before = fit.hashes(net)
            for v in views:
                label = f"{v}-s{w}"
                data,stats = source.inverse.load(gpu,archive,w,v)
                detail,out = check_panel(net,data,stats,cache,root,label,operators,weights,inputs,
                                         record["panels"][label],args.pilot)
                check(before == fit.hashes(net),"Mutable operator")
                details[label] = detail
                if not args.pilot:
                    panels[label] = losses(data,out)
            del net
            gc.collect()
            torch.cuda.empty_cache()
    check(spec == run.design(gpu,args.pilot)[0] and record == read(submitted), "Revised transfer stream")
    if not args.pilot:
        info = {str(i):{k:m.info for k,m in cells.items()} for i,cells in operators.items()}
        result = dict(submitted=sha(submitted),checks=details,inverses=info,episodes=panels,
                      overall=summarize(list(panels.values())),
                      cameras={v:summarize([panels[f"{v}-s{w}"] for w in seeds]) for v in views},
                      weights={str(w):summarize([panels[f"{v}-s{w}"] for v in views]) for w in seeds})
        run.receipt.seal(root/"scores.json",result,args.verify)
    print("Verified UR5 transfer controls",len(details),(stop-start)//4,flush=True)


if __name__ == "__main__":
    audit(source.sensors.earlier.options())
