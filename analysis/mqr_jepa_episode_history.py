"""Audit persistent UR5 history with explicit real rotations and whole-prefix solves."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_compact_recording as bounded
from analysis import mqr_jepa_recording as legacy
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_episode_history as run

old, sha = run.old, run.sha


def rotation(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Real left multiplication, one independent 4x4 matrix per latent coordinate."""
    i, j, k = np.moveaxis(x, -1, 0)
    a = np.ones_like(i)
    m = np.stack((a,-i,-j,-k, i,a,-k,j, j,k,a,-i, k,-j,i,a), -1).reshape(*i.shape, 4, 4)
    return (m@q[..., None])[..., 0]/np.linalg.norm(m[..., 0], axis=-1, keepdims=True)


def replay(events: np.ndarray, ids: np.ndarray, mode: str, intervention: str = "none") -> np.ndarray:
    """Apply each episode serially and independently from the production segmented scan."""
    check(mode in ("carry","prior_sum","prior_ema","no_surprise","clock"), "Unexpected episode state")
    base = np.zeros((events.shape[2], 4))
    base[:, 0] = 1.
    result = []
    for i, row in enumerate(events):
        if i==0 or ids[i]!=ids[i-1]:
            slow, total = base.copy(), np.zeros_like(base[:, 1:])
        if mode in ("prior_sum","prior_ema"):
            slow = np.column_stack((np.ones(len(total)), total))
            slow /= np.linalg.norm(slow, axis=1, keepdims=True)
        q = base if intervention=="erase" else slow
        for j, x in enumerate(row):
            q = rotation(q, x*np.exp2(float(j-4)))
        result.append(q)
        if intervention=="recent":
            slow = base.copy()
        for j in ([0,2,1,3,4] if intervention=="swap" else range(5)):
            value = row[j]/np.sqrt(5.)
            if mode=="clock":
                value[:] = (0.1, 0., 0.)
            elif mode=="no_surprise":
                value[:, 1] = 0.
            if mode in ("prior_sum","prior_ema"):
                total = (.8 if mode=="prior_ema" else 1.)*total + value
            else:
                slow = rotation(slow, value)
    check(abs(np.linalg.norm(result, axis=2)-1.).max()<1.e-11, "State norm drift")
    return np.array(result).reshape(len(events), -1)


def features(v: np.ndarray, terms: list, ids: np.ndarray, mode: str, n: int) -> tuple:
    if mode in ("none","fast","ema"):
        values, size = bounded.features(v, terms, "ring" if mode=="fast" else mode, n)
        return dict(online=values["online"]), size, 0
    shared = np.column_stack(terms)/np.sqrt(len(terms))
    h = replay(v, ids, mode)
    variants = {"online":h}
    if mode=="carry":
        variants.update({k:replay(v, ids, mode, k) for k in ("erase","recent","swap")})
    x = {k:np.column_stack((np.sqrt(.85)*shared, np.sqrt(.15)*legacy.scale(a, h[:n])))
         for k,a in variants.items()}
    chart = 8*(shared.shape[1]+len(terms)+h.shape[1]+1+v.shape[2]*6)
    state = 8*v.shape[2]*(3 if mode in ("prior_sum","prior_ema") else 4)
    return x, chart, state


def collision(v: np.ndarray, direct: np.ndarray, ids: np.ndarray, n: int) -> dict:
    """Find similar observed inputs with different longer histories, using no labels."""
    eligible = np.flatnonzero(np.r_[False, ids[1:]==ids[:-1]])
    support = eligible[eligible<n]
    distance = cdist(direct[eligible], direct[support], "euclidean")
    distance[ids[eligible, None]==ids[support]] = np.inf
    nearest = distance.argmin(1)
    small = distance[np.arange(len(eligible)), nearest]
    check(np.isfinite(small).all(), "No distinct support episode")
    past = v[eligible-1]-v[support[nearest]-1]
    long = np.linalg.norm(past.reshape(len(past), -1), axis=1)
    reference = eligible<n
    a,b = (float(np.median(values[reference])) for values in (small, long))
    test = ~reference
    selected = test & (small<=a) & (long>=b)
    return dict(direct=a, history=b, older=(eligible[test]-n).tolist(), rows=(eligible[selected]-n).tolist(),
                match=support[nearest[selected]].tolist(), episodes=np.unique(ids[eligible[selected]]).tolist())


def rebuild(name: str, coords: dict, y: np.ndarray, ids: np.ndarray, first: int) -> tuple:
    group = [np.flatnonzero((ids>=i)&(ids<i+4)) for i in range(first, int(ids[-1])+1, 4)]
    n = group[0][0]
    center = y[:n].mean(0)
    output = {}
    x = coords["online"]
    shuffled = y.copy()
    for j, block in enumerate(group):
        k = block[0]
        rhs = np.column_stack((y[:k]-center, shuffled[:k]-center))
        gram = x[:k].T@x[:k] + .05*np.eye(x.shape[1])
        current, wrong = np.split(solve(gram, x[:k].T@rhs, assume_a="pos"), 2, axis=1)
        if not j:
            frozen = current.copy()
        values = {name:x[block]@current+center, name+"_fixed":x[block]@frozen+center}
        if name=="carry":
            values.update(wrong=x[block]@wrong+center,
                          mean=values[name+"_fixed"]+(y[:k]-center).mean(0))
            for key in ("swap","erase","recent"):
                values[key] = coords[key][block]@current+center
        for key,value in values.items():
            output.setdefault(key, []).append(value)
        count = np.unique(ids[block], return_counts=True)[1].max()
        order = block[(np.arange(len(block))-count)%len(block)]
        check(np.all(ids[block]!=ids[order]), "Incorrect sham update")
        shuffled[block] = y[order]
    return {k:np.concatenate(parts) for k,parts in output.items()}, group


def expense(width: int, dimension: int, columns: int, chart: int, state: int, policy: bool) -> tuple:
    """Return persistent and persistent-plus-pending bytes for one active episode."""
    resident = chart+state+8*(int(policy)+width*(width+dimension)+width**2+(1+width)*columns)
    return resident, resident+8*128*width


def verify(data: dict, task: str, meta: dict, output: dict, bases: dict, first: int) -> dict:
    indices = data["starts"]
    ids = indices[:, 0].astype(int)
    n = int((ids<first).sum())
    v = legacy.events(data, n)
    terms, truth, cap = legacy.task_features(data, task, n)
    check((meta["limit"] is None if cap is None else abs(meta["limit"]-cap)<1.e-12),
          "Wrong support threshold")
    roster = {k:(k,256) for k in ("carry","prior_sum","prior_ema","clock","no_surprise","fast","none","ema")}
    roster.update(wide=("none",356), wide_ema=("ema",276))
    check(set(meta["logs"])==set(bases)==set(roster), "Changed candidates")
    errors, coords, paired = {}, {}, {}
    initial = np.flatnonzero(indices[n:,1]==0)
    for name, (mode, width) in roster.items():
        inputs, chart, state = features(v, terms, ids, mode, n)
        if name in ("none","fast"):
            paired[name] = collision(v, inputs["online"], ids, n)
        anchors = np.random.default_rng(49031).permutation(n)[:width]
        feature_count = inputs["online"].shape[1]
        receipt = meta["logs"][name]
        check(anchors.tolist()==receipt["anchors"] and receipt["width"]==feature_count
              and len(anchors)==width, "Wrong landmarks")
        expected_state = 0 if mode in ("fast","none","ema") else (
            4608 if mode in ("prior_sum","prior_ema") else 6144)
        check(state==receipt["state"]==expected_state, "Unexpected state size")
        budget = 4216872 if task=="policy" else 4196296
        fields = feature_count, truth.shape[1], chart, state, task=="policy"
        cost, peak = expense(width, *fields)
        check((cost,peak)==(receipt["resident"],receipt["limit"]) and peak<=budget
              and (mode!="carry" or peak==budget), "Wrong storage accounting")
        if name in ("wide","wide_ema"):
            check(expense(width+1, *fields)[1]>budget, "Unused larger comparator")
        mapped = bounded.mapping(inputs, anchors)
        gap = float(abs(bases[name]-mapped["online"]).max())
        check(gap<1.e-8 and bases[name].shape==mapped["online"].shape, "Changed dictionary")
        coords[name] = gap
        predictions, groups = rebuild(name, mapped, truth, ids, first)
        for i,(rows,batch) in enumerate(zip(groups,receipt["batches"],strict=True)):
            approved = dict(prefix=int(rows[0]), rows=len(rows), pending=8*len(rows)*width,
                            features=digest(bases[name][rows]),
                            issued={k:digest(output[k][rows-n]) for k in predictions})
            check(len(rows)<=128 and batch==approved, "Altered batch or timing")
            if i==0:
                for key in predictions:
                    if key not in ("swap","recent","erase"):
                        check(np.allclose(output[key][rows-n],output[name][rows-n],rtol=1.e-11,atol=1.e-11),
                              "Adaptation before first feedback")
        for key, expected in predictions.items():
            check(output[key].shape==expected.shape and key not in errors, "Duplicated method")
            errors[key] = float(abs(output[key]-expected).max())
            check(errors[key] < 1.e-8, f"Failed full refit of {key} ({errors[key]})")
            if key in ("swap","erase","recent"):
                same = initial if key!="recent" else np.flatnonzero(indices[n:,1]<50)
                check(np.allclose(output["carry"][same],output[key][same],rtol=1.e-11,atol=1.e-11),
                      "Past-only intervention changed a decision without that past")
    check(set(errors)==set(output), "Missing output")
    return dict(outputs=errors, coordinates=coords, matches=paired)


def slices(predictions: dict, target: np.ndarray, indices: np.ndarray, pairs: dict) -> dict:
    """First, older and strictly longer-than-one-window diagnostics, by episode."""
    ids, starts = indices.astype(int).T
    subsets = dict(first=np.flatnonzero(starts==0), later=np.flatnonzero(starts>0),
                   third=np.flatnonzero(starts>=50))
    for key, match in pairs.items():
        subsets["collision_"+key] = np.asarray(match["rows"], int)
    results = {}
    for tag, ix in subsets.items():
        labels = np.unique(ids[ix])
        errors = {}
        for k, x in predictions.items():
            mse = np.square(x[ix]-target[ix]).mean(1)
            errors[k] = [float(mse[ids[ix]==i].mean()) for i in labels]
        results[tag] = dict(windows=len(ix), ids=labels.tolist(), errors=errors)
    return results


def score(label: str, parts: dict, parent: dict, records: dict, cache: Path, pilot: int) -> dict:
    first, stop = (72,80) if pilot else (80,136)
    data = {k:np.concatenate([parts[s][k] for s in ("support","validation","test") if s in parts]).astype(float)
            for k in ("z","raw","one_step","context","starts")}
    index = data["starts"]
    ids = index[:, 0].astype(int)
    n = int((ids<first).sum())
    previous = np.flatnonzero(index[:, 1]!=0)-1
    check(len(ids)==(558 if pilot else 909) and (pilot or n==558)
          and np.array_equal(np.unique(ids), np.arange(stop)) and np.array_equal(ids,index[:, 0])
          and np.array_equal(index,np.asarray([(e,25*j) for e in range(stop) for j in range((ids==e).sum())]))
          and np.array_equal(data["z"][previous,5:11],data["z"][previous+1,:6])
          and np.array_equal(data["raw"][previous,25:],data["raw"][previous+1,:25]), "Broken sequence")
    ids, z = ids[n:], data["z"][n:]
    baseline, details = {}, {}
    if not pilot:
        baseline = legacy.visual_baselines(data)
        baseline["policy"] = dict(zero=np.zeros((len(z),50)),**legacy.past(label,parts,parent))
    check(set(records)=={"f25","policy"}, "Changed outcomes")
    for task in run.TASKS:
        meta = records[task]
        name = f"{label}-{task}"
        output = old.prior.fit.retrieve(cache/(name+".npz"),meta["arrays"])
        bases = old.prior.fit.retrieve(cache/(name+"-phi.npz"),meta["coordinates"])
        comparisons = verify(data, task, meta, output, bases, first)
        if not pilot:
            prior = run.previous
            signature = read(prior.OUT/"submitted.json")["cells"][label][task]["arrays"]
            frozen = old.prior.fit.retrieve(prior.CACHE/"native"/(name+".npz"),signature)
            for key, alias in (("none","none"),("fast","ring"),("ema","ema")):
                old_name = alias+("_absolute" if task=="f25" else "")
                for suffix in ("","_fixed"):
                    check(np.array_equal(frozen[old_name+suffix],output[key+suffix]),
                          "Changed prior 256-landmark control "+key)
            target = data["raw"][n:,25:].reshape(len(z),50) if task=="policy" else z[:,10]
            methods = {**baseline[task], **output}
            rows = {k:legacy.metrics(a,target,z,ids,task) for k,a in methods.items()}
            spectra = {k:{g:legacy.spread(a,target,z,lo,hi,ids,task) for g,(lo,hi) in legacy.GROUPS.items()}
                       for k,a in methods.items()}
            partition = slices(methods, target, index[n:], comparisons["matches"])
            details[task] = dict(errors=comparisons, rows=rows, spectra=spectra, slices=partition)
        print("Rebuilt slow memory",label,task,flush=True)
    return dict(episodes=np.unique(ids).tolist(), counts=np.unique(ids,return_counts=True)[1].tolist(),
                tasks=details)


def pool(cells: list, task: str) -> dict:
    """Summarize prequential error over the same four-episode batches for every model."""
    cells = [p["tasks"][task] for p in cells]
    means = {k:{label:np.mean([p["rows"][k][label] for p in cells], axis=0)
                for label in row} for k,row in cells[0]["rows"].items()}
    groups = {}
    for name,(lo,hi) in legacy.GROUPS.items():
        groups[name] = {k:{label:float(value[lo-80:hi-80].mean()) for label,value in row.items()}
                        for k,row in means.items()}
        for key,row in groups[name].items():
            row.update({k:float(np.mean([p["spectra"][key][name][k] for p in cells]))
                        for k in cells[0]["spectra"][key][name]})
    err = {k:v["mse"] for k,v in means.items()}
    tests = {k:legacy.compare(v-err["carry"]) for k,v in err.items() if k!="carry"}
    for k in ("fast","none","prior_ema","wide"):
        tests["update_over_"+k] = legacy.compare(err["carry_fixed"]-err["carry"]-err[k+"_fixed"]+err[k])
    details = {}
    for tag in cells[0]["slices"]:
        # Matches may vary by camera/weight. Do not pad missing episodes or pool rows as trials.
        parts = [p["slices"][tag] for p in cells]
        kept = [p for p in parts if p["ids"]]
        detail = details[tag] = dict(windows=[p["windows"] for p in parts],
            episodes=[len(p["ids"]) for p in parts], mse={})
        for name in means:
            if kept:
                detail["mse"][name] = float(np.mean([np.mean(p["errors"][name]) for p in kept]))
    evidence = ("erase","swap","recent","clock","fast","none","prior_ema","prior_sum",
                "wide","ema","wide_ema","no_surprise")
    updates = ("carry_fixed","mean","wrong","update_over_fast","update_over_none",
               "update_over_prior_ema","update_over_wide")
    return dict(groups=groups, benefits=tests, slices=details,
                better={k:tests[k]["gain"]>0 for k in evidence},
                online_better=all(tests[k]["gain"]>0 for k in updates),
                mean_gain_everywhere=all(tests[k]["gain"]>0 for k in evidence))


def audit(pilot: int, verify_only: bool) -> None:
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    root,cache = run.paths(pilot)
    spec = run.design(gpu)
    receipt = sha(root/"submitted.json")
    if not pilot:
        check(read(root/"submitted.verified.json")==dict(record=receipt),"Missing second submission")
    record = read(root/"submitted.json")
    check(record["pilot"]==pilot and record["design"]==sha(root/"design.json")
          and spec==read(root/"design.json"),"Changed configuration")
    sources,parent = run.previous.inventory(bool(pilot))
    panels = {}
    for view in old.prior.VIEWS:
        for w in TRAIN:
            label = f"{view}-s{w}"
            parts = old.prior.load(gpu,view,w,sources)
            panels[label] = score(label,parts,parent[label],record["cells"][label],cache,pilot)
            if pilot:
                check(set(record["cells"])=={label},"Unexpected pilot groups")
                print("Verified episode pilot",label,flush=True)
                return
    check(panels.keys()==record["cells"].keys() and len(panels)==6 and
          all(p["episodes"]==list(range(80,136)) and p["counts"]==panels["image-s0"]["counts"]
              for p in panels.values()),"Unpaired UR5 slots")
    summary = {}
    for view in ("both",*old.prior.VIEWS):
        values = [p for k,p in panels.items() if view=="both" or k.startswith(view+"-")]
        summary[view] = {task:pool(values,task) for task in run.TASKS}
    candidate = {task:all(row[task]["mean_gain_everywhere"] for row in summary.values())
                 for task in run.TASKS}
    online = {task:candidate[task] and all(row[task]["online_better"] for row in summary.values())
              for task in run.TASKS}
    check(spec==run.design(gpu) and sha(root/"submitted.json")==receipt,"Study changed")
    output = root/"scores.json"
    run.save(output,dict(submitted=receipt,panels=panels,summary=summary,candidate=candidate,
                         online_candidate=online),verify_only)
    if verify_only:
        run.save(output.with_suffix(".verified.json"),dict(record=sha(output)),False)
    print("Verified episode history",len(panels),flush=True)


if __name__=="__main__":
    args = run.options()
    audit(args.pilot,args.verify)
