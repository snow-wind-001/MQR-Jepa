"""Verify raw-camera online decision histories and compare capacity gains between camera inputs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, TRAIN, check, digest, read
from experiments import mqr_jepa_raw_growth as run

audit, camera, trial = run.replay.audit, run.camera, run.trial
net, fit, sha, sim = run.run, run.fit, run.sha, run.sim
NAMES = audit.NAMES
PRIMARY = NAMES.index("grow")


def checked(path: Path, pilot: int) -> dict:
    check(pilot or read(path.with_suffix(".verified.json"))==dict(record=sha(path)), "Missing repeat")
    return read(path)


def reference(data, key: str) -> tuple:
    """Rebuild the five raw actions using the independent chronological decomposition."""
    old, observed, scale, *_ = net.material(data,key)
    active = observed["active"][:,0]
    request, commands = camera.physical.reconstruct(observed["requests"][:,0],active,scale)
    real = {"active":observed["active"],"requests":np.concatenate((request,request),1)}
    for name in ("start","target","paths"):
        real[name] = np.repeat(observed[name][:,:1],10,axis=1)
    x = audit.ref.descriptors(old,real,scale)
    target = real["start"][active,5].astype(float)-old["paths"][active,0,-1]
    return x,real,target,commands


def result(arms: np.ndarray, raw: dict, local: dict, active: np.ndarray, depth: int) -> dict:
    """Only column local uses the other sensor. Every online action indexes the raw menu."""
    check(arms.shape==(len(active),len(NAMES)) and arms.dtype.kind in "iu" and
          not arms[:,0].any() and np.all(arms[:,1]==5) and np.all((arms[:,2:]>=0)&(arms[:,2:]<5))
          and not arms[~active,2:].any() and depth in (1,2,3), "Illegal raw arm or depth")
    if depth==1:
        check(np.array_equal(arms[:,PRIMARY],arms[:,NAMES.index("mask")]), "Missing growth ablation")
    for name in ("stop","success","sent","effective"):
        check(np.array_equal(raw[name][:,0],local[name][:,0]), "Wrong Direct reference")
    truth = {k:np.concatenate((raw[k],local[k][:,5:6]),1) for k in raw}
    check(np.all((truth["stop"]>25)==active[:,None]) and truth["success"][~active].all(),
          "Unexpected native support")
    y = np.take_along_axis(truth["success"],arms,axis=1)
    baseline = arms[:,PRIMARY]
    changed = {f:audit.ref.changed(truth,arms,f,baseline) for f in ("sent","effective")}
    stops = np.take_along_axis(truth["stop"],arms,axis=1)
    check(np.all((stops==stops[:,[PRIMARY]]) | changed["sent"])
          and np.all((y==y[:,[PRIMARY]]) | changed["sent"])
          and np.all(changed["effective"]<=changed["sent"]), "Outcome change without issued requests")
    return dict(actions=arms,success=y,live=active,depth=np.full(len(y),depth),**changed)


def bind(args) -> tuple:
    path, cache = run.roots(args)
    config = read(path/"design.json")
    book = checked(path/"submitted.json",args.pilot)
    check(config==run.design(args,config["gpu"]) and book["design"]==sha(path/"design.json"),
          "Changed online inputs")
    return path, cache, book


def verify_task(args) -> None:
    path, cache, book = bind(args)
    _, raw, single, recording, sessions, _ = run.parents(args)
    opts = camera.trial.options(args)
    _, trained, report, _, data = trial.parents(opts)
    original = fit.retrieve(single/"outcomes.npz",read(raw/"outcomes.json")["arrays"])
    weights = []
    for seed in net.SEEDS:
        model = report["models"]["ring"][str(seed)]
        tag = model["selected"]
        fields = fit.retrieve(trained/"ring"/str(seed)/(tag+".npz"), model["candidates"][tag]["weights"])
        weights.append({k:v.astype(float) for k,v in fields.items()})
    batches = {k:(w,s,slice(16*i,16*(i+1))) for i,(k,w,s) in enumerate(camera.native.batches(args.pilot))}
    raw_rows, events, reports = [],[],{}
    for w in TRAIN:
        keys = [k for k,(j,_,_) in batches.items() if j==w]
        if not keys:
            continue
        check(keys==sorted(book["logs"][str(w)]) and len(keys)==(1 if args.pilot else 16),
              "Missing or reordered feedback")
        history = {k:audit.History(k) for k in run.modes}
        items, timeline = [],[]
        for key in keys:
            log = book["logs"][str(w)][key]
            check(set(log)==set(run.modes),"Wrong online comparators")
            x, new, target, commands = reference(data,key)
            active = x[-1]
            slots = np.flatnonzero(active)
            prior = audit.probabilities(weights,x,x[5])
            fields = ("success","stop","sent","effective")
            raw_end = net.plan.get(recording/(key+".npz"),sessions["batches"][key]["arrays"],fields)
            local = net.plan.get(data.cache/(key+".npz"),data.physical["batches"][key]["arrays"],fields)
            arms = np.zeros((len(active),len(NAMES)),np.int64)
            arms[:,1] = 5
            details = {}
            for kind, tracker in history.items():
                note = log[kind]
                choices, details[kind] = tracker.record(key,cache,note,x,weights,new,target,prior,
                                                       raw_end["success"][active],report["fallback"])
                for k, choice in choices.items():
                    arms[active,NAMES.index(k)] = choice
                ix = slots, choices[kind]
                issued = run.replay.check_requests(commands[ix],raw_end["sent"][ix],raw_end["stop"][ix]-25)
                check((digest(commands[ix]),issued,int(np.minimum(raw_end["stop"][:,0],25).sum()))==
                      (note["command"],note["issued"],note["first_count"]), "Unmatched real queue")
            row = result(arms,raw_end,local,active,details["grow"]["depth"])
            _, s, block = batches[key]
            row.update(source=np.asarray(data.cfg["origins"][s],np.int64),weight=np.full(len(active),w))
            check(np.array_equal(original["origin"][block],row["source"]) and
                  np.array_equal(original["weight"][block],row["weight"]) and
                  np.array_equal(original["action"][block,0,camera.RING],arms[:,NAMES.index("single")]) and
                  np.array_equal(original["success"][block,0,camera.RING],row["success"][:,NAMES.index("single")]),
                  "Changed original single-episode readout")
            items.append(row)
            timeline.append(details)
            print("Rebuilt raw online queues",args.task,w,key,flush=True)
        raw_rows.extend(items)
        events.extend(timeline)
        reports[str(w)] = audit.summaries(audit.combine(items),timeline)
    rows = audit.combine(raw_rows)
    check(book==bind(args)[2] and set(reports)==set(book["logs"]) and
          len(np.unique(rows["source"][:,0]))==len(rows["source"])==(16 if args.pilot else 768),
          "Changed raw stream")
    record = dict(names=list(NAMES),submitted=sha(path/"submitted.json"),weights=reports,timeline=events,
                  stats=audit.summaries(rows,events),arrays=fit.retain(cache/"rows.npz",rows,args.verify))
    sim.write(path/"audit.json",record,args.verify)
    print("Verified raw online stream",args.task,len(rows["live"]),flush=True)


def comparison(raw: dict, local: dict) -> dict:
    """Per-stream effect of using the raw image, without treating episodes as i.i.d."""
    check(all(np.array_equal(raw[k],local[k]) for k in ("source","weight","live"))
          and np.array_equal(raw["success"][:,:2],local["success"][:,:2]),
          "Different histories or camera baselines")
    pairs = {k:("grow",k) for k in ("single","one","two","three","reserve","mask","previous",
                                    "no_image","no_value","direct","local")}
    pairs.update({"three_minus_"+k:("three",k) for k in ("sum","recent","swap")})
    result = {}
    for key,(left,right) in pairs.items():
        d = []
        record = {}
        for view, data in (("raw",raw),("local",local)):
            hit = data["success"][:,NAMES.index(left)]
            ref = data["success"][:,NAMES.index(right)]
            diff = hit.astype(int)-ref
            d.append(diff)
            record[view] = dict(saved=int((diff>0).sum()),lost=int((diff<0).sum()),net=int(diff.sum()))
        delta = d[0]-d[1]
        result[key] = dict(record,interaction=int(delta.sum()),histogram=np.bincount(delta+2,minlength=5).tolist())
    return result


def aggregate(verify: bool) -> None:
    root = net.src.OUT
    seals = [root/(name+".json") for name in ("frame_growth","raw_feedback")]
    paths = []
    for task in TASKS:
        args = argparse.Namespace(task=task,pilot=0,nvidia=False)
        raw, cache = run.roots(args)
        local, archive = trial.roots(args)
        paths.append((task,raw,cache,local,archive))
        seals.extend((raw/"audit.json",raw/"submitted.json",local/"audit.json"))
    check(all(p.with_suffix(".verified.json").is_file() and
              read(p.with_suffix(".verified.json"))==dict(record=sha(p)) for p in seals), "Unverified streams")
    manifest = {str(p.relative_to(root)):sha(p) for p in seals}
    local_summary, frozen = map(read,seals[:2])
    receipts, merged, old, logs, streams = {},[],[],[],{}
    for task, path, cache, local, archive in paths:
        args = argparse.Namespace(task=task,pilot=0,nvidia=False)
        bind(args)
        config = read(path/"design.json")
        check(config["local"]==local_summary["receipts"][task] and config["raw"]==frozen["receipts"][task],
              "Mismatched camera reference")
        batch, prior = read(path/"audit.json"),read(local/"audit.json")
        check(batch["names"]==prior["names"]==list(NAMES) and batch["submitted"]==sha(path/"submitted.json"),
              "Changed stream or method order")
        x = fit.retrieve(cache/"rows.npz",batch["arrays"])
        y = fit.retrieve(archive/"rows.npz",prior["arrays"])
        check(len(x["weight"])==768 and batch["stats"]==audit.summaries(x,batch["timeline"]) and
              prior["stats"]==local_summary["tasks"][task], "Wrong source count or summary")
        streams[task] = {}
        for w in TRAIN:
            def choose(table):
                return {k:v[table["weight"]==w] for k,v in table.items()}
            xp, yp = choose(x),choose(y)
            check(len(xp["weight"])==256, "Missing weight")
            streams[task][str(w)] = comparison(xp,yp)
        receipts[task] = dict(arms=batch["stats"],weights=batch["weights"],changes=comparison(x,y))
        merged.append(x)
        old.append(y)
        logs.extend(batch["timeline"])
    results = audit.summaries(audit.combine(merged),logs)
    primary = results["controls"]
    errs = results["updates"]["grow"]
    gate = all(primary[k]["saved"]>primary[k]["lost"] for k in ("single","three","one","mask"))
    gate = gate and errs["visual"] is not None and errs["visual"]<errs["mask_visual"] and errs["brier"]<errs["mask_brier"]
    record = dict(evidence=manifest,names=list(NAMES),tasks=receipts,streams=streams,overall=results,
                  changes=comparison(audit.combine(merged),audit.combine(old)),joint_gain=gate)
    check(all(sha(root/k)==v for k,v in manifest.items()),"Changed stream record")
    sim.write(root/"raw_growth.json",record,verify)
    print("Verified original-image online capacity comparisons",flush=True)


if __name__=="__main__":
    options = net.direction.options(__doc__,True)
    if options.task=="all":
        aggregate(options.verify)
    else:
        verify_task(options)
