"""Audit frozen four-task forecasts, kernel ablations, executed commands and physical stops."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_consistency as health
from analysis import mqr_jepa_intact_outcomes as paired
from analysis import mqr_jepa_kernel_reference as reference
from analysis.mqr_jepa_arrival_live import unpack_array
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, executed, read
from experiments import mqr_jepa_kernel_adjoint as study

ARMS, PRIMARY, sha = study.ARMS, study.PRIMARY, study.sha


def independent_path(env, task: str, archive, start: int, commands: np.ndarray, seed: int) -> tuple:
    """Check each stored action through the first hit, independently of the submitted branch."""
    env.reset(seed=seed)
    if task == "reacher":
        target = archive["qpos"][start+25]
        env.set_state(archive["qpos"][start],archive["qvel"][start])
        env.set_target_qpos(target)
        check(env.action_repeat==2 and env.env.task.qpos_threshold==.05, "Changed internal action repeat")
    else:
        channel = archive["state" if task == "pusht" else "proprio"]
        target = channel[start+25]
        env._set_state(channel[start])
        env._set_goal_state(target.copy())
    path = []
    for cmd in commands:
        if task == "reacher":
            for _ in range(2):
                hit = env.env.step(cmd.astype(env.action_spec_dtype)).last()
                x = env.env.physics.data.qpos.copy()
                valid = bool(np.max(np.abs(x-target)) < .05)
                check(valid == bool(hit), "Wrong internal Reacher hit")
                if valid:
                    break
        else:
            value,_,hit,truncated,_ = env.step(cmd.copy())
            check(not truncated, "Premature environment truncation")
            if task == "pusht":
                x = value["state"][:5]
                delta = abs(x[-1]-target[4])
                valid = np.linalg.norm(x[:4]-target[:4]) < 20. and min(delta,2*np.pi-delta)<np.pi/9
            else:
                x = env.agent_position.numpy().copy()
                valid = np.linalg.norm(x-np.asarray(target,dtype=np.float32)) < 16.
            check(bool(hit) == bool(valid), "Physical measure disagrees with native criterion")
        path.append(x)
        if valid:
            break
    return int(valid),np.asarray(path,dtype=float)


def compare(commands: dict, submitted: dict) -> None:
    """Derive the first issued change and veto all outcome changes without an action difference."""
    for name, x in commands.items():
        entry = submitted[name]
        check(len(x) == entry["stop"] and entry["issued"] == digest(x), "Incorrect delivered commands")
        for k in ("direct", "ring", "adjoint"):
            y = commands[k]
            t = min(len(x),len(y))
            diff = x[:t].astype(float)-y[:t]
            ids = np.flatnonzero(np.any(diff!=0.,axis=1))
            first = 1+int(ids[0]) if len(ids) else 0
            if not first:
                check(entry["stop"] == len(y) and entry["success"] == submitted[k]["success"],
                      "Outcome without physical action")
            rec = entry["change"][k]
            check(first == rec["first"] and (not first or first>=36)
                  and np.isclose(np.sqrt(np.sum(diff**2, axis=1).max()), rec["peak"], rtol=1.e-10,atol=0.),
                  "Incorrect intervention position")


def verify_physics(env, archive, row: dict, old: dict, actions: dict, summary: list) -> list:
    task, inputs = row["task"], row["trace"]["updates"]
    main, nominal = executed(row), executed(old)
    n = row["n_eval"]
    check(n==len(summary)==len(row["starts"])==100 and set(actions)==set(ARMS), "Missing paired sources")
    width = row["scale"][0]
    # Rebuild the release scaler and transform only the actually requested plans.
    from sklearn.preprocessing import StandardScaler
    m = StandardScaler()
    m.mean_,m.scale_ = np.asarray(row["scale"])
    m.n_features_in_ = len(width)
    after = {}
    if len(inputs)==2:
        for k,cmd in actions.items():
            after[k] = m.inverse_transform(cmd.reshape(-1,len(width))).reshape(-1,25,len(width))
            check(np.array_equal(after[k][:,:10],after["direct"][:,:10]), "Intervention before command 36")
    records = []
    for i, (episode,offset) in enumerate(row["starts"]):
        pos = int(archive["ep_offset"][episode])+offset
        base_t = old["trace"]["live_steps"][i]
        shared = base_t <= 35
        trial = summary[i]
        check(shared==trial["shared"] and set(trial["arms"])==set(ARMS), "Wrong physical denominator")
        assigned = {}
        memory = {}
        for name in ARMS:
            facts = trial["arms"][name]
            stop = facts["stop"]
            check(1<=stop<=50 and (stop==50 or facts["success"]==1), "Invalid duration")
            if base_t <= 25:
                cmd = nominal[:base_t,i]
            else:
                j = inputs[1]["slots"].index(i)
                cmd = np.vstack((nominal[:25,i],after[name][j]))
            issued = assigned[name] = cmd[:stop]
            if shared:
                path = np.asarray(row["physical"][i]["after"],dtype=float)
                hit = int(old["episode_successes"][i])
                check(base_t==stop and np.array_equal(issued,nominal[:stop,i]),"Shared trajectory mismatch")
            else:
                check(task!="cube" and len(cmd)==50 and len(issued)>=36, "Invalid native replay")
                signature = digest(cmd)
                if signature not in memory:
                    seed = row["eval_seed"]+i if task=="pusht" else i+11
                    memory[signature] = independent_path(env,task,archive,pos,cmd,seed)
                hit,path = memory[signature]
                check(np.array_equal(path[:35],row["physical"][i]["after"][:35]), "Physics changed before update")
            check(hit==facts["success"] and len(path)==stop and digest(path)==facts["positions"],
                  "Stored physical trajectory mismatch")
            if name in ("direct","ring"):
                r, x = (old,nominal) if name=="direct" else (row,main)
                check(r["trace"]["live_steps"][i]==stop and bool(r["episode_successes"][i])==bool(hit)
                      and np.array_equal(x[:stop,i],issued), "World did not execute the signed branch")
        check(len(memory)==trial["unique"], "Wrong number of executed branches")
        compare(assigned,trial["arms"])
        clamped = {}
        if task=="tworoom":
            for name,values in assigned.items():
                a, b = (np.clip(x.astype(np.float32),-1.,1.) for x in (values,assigned["direct"]))
                n = min(len(a),len(b))
                clamped[name] = bool((a[:n]!=b[:n]).any())
                if not clamped[name]:
                    check(len(a)==len(b) and trial["arms"][name]["success"]==trial["arms"]["direct"]["success"],
                          "Result changed without an applied TwoRoom command")
        records.append(dict(task=task,train=row["train_seed"],draw=row["eval_seed"],slot=i,
                            episode=episode,offset=offset,replanned=base_t>25,live=not shared,
                            arms=trial["arms"],clamped=clamped))
    return records


def describe(x: np.ndarray) -> dict:
    check(x.ndim==1 and len(x)>0 and np.isfinite(x).all(),"Missing observations")
    return dict(n=len(x),mean=float(x.mean()),quantiles=np.quantile(x,[0.,.1,.5,.9,1.]).tolist())


def angles(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x,y = x.reshape(len(x),-1).astype(float),y.reshape(len(y),-1).astype(float)
    scale = np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)
    return np.divide(np.sum(x*y,axis=1),scale,out=np.zeros(len(x)),where=scale>0.)


def numerical(submission: dict, primary: dict) -> dict:
    if not submission:
        return {}
    def extract(key,field):
        return unpack_array(submission[key][field])[:,2:]
    rows = {}
    for label, values in submission.items():
        beta = np.asarray(values["beta"])
        scale = np.asarray(values["factor"])
        gradient, step = extract(label,"gradient"), extract(label,"step")
        g0, s0 = extract("adjoint","gradient"), extract("adjoint","step")
        change = np.linalg.norm(step.reshape(len(step),15,-1),axis=2).max(1)
        ratio = np.linalg.norm((gradient-g0).reshape(len(step),-1),axis=1)
        ratio /= np.maximum(np.linalg.norm(g0.reshape(len(step),-1),axis=1),1.e-12)
        row = dict(beta=beta, actual=beta*scale, clipped=(scale<1.).astype(float),
                   relative_gradient=ratio, gradient_cosine=angles(gradient,g0),
                   action_cosine=angles(step,s0), limit=(change>=.2-1.e-6).astype(float),
                   step=change)
        check(len(beta)==len(primary["trace"]["updates"][1]["slots"]), "Missing replan coefficient")
        rows[label] = {k:v.tolist() for k,v in row.items()}
    return rows


def bindings(folder: Path, selection: str, task: str, expected: set) -> dict:
    signatures = {}
    for phase,attempt in product(("world","branch"), (1,2)):
        key = phase+str(attempt)
        proof = folder/(key+"-"+task+".json")
        receipt = read(proof)
        check(receipt["phase"]==phase and receipt["attempt"]==attempt and receipt["selection"]==selection
              and receipt["gpu"]==study.panel.environment()["gpu"] and set(receipt["cells"])==expected,
              "Missing complete dual pass")
        for name,digest_value in receipt["cells"].items():
            check(sha(folder/key/(name+".json"))==digest_value, "Changed submission")
        signatures[proof.name] = sha(proof)
    return signatures


def confirm(path: Path, selection: str, inputs: dict, write: bool) -> str:
    """Only a successful second computation issues a receipt for the first output."""
    proof = path.with_suffix(".verified.json")
    payload = dict(selection=selection, inputs=inputs, output=sha(path))
    if write and not proof.exists():
        study.panel.create(proof,payload)
    check(proof.is_file() and read(proof)==payload, "Missing independent verification receipt")
    return sha(proof)


def verify_task(folder: Path, design: dict, selection: str, task: str, pilot: bool, verify: bool) -> None:
    study.e1.bind_gpu()
    import cv2
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    cv2.setNumThreads(1)
    expected = {study.name(task,w,d) for w,d in product(design["weights"],design["draws"])}
    signatures = bindings(folder,selection,task,expected)
    rows, diagnostics = [], {}
    if pilot:
        _,book = study.previous.development()
        example = next(iter(book.values()))["reference"]
    archive_path = study.HOME/"datasets"/(TASKS[task]+".h5")
    with h5py.File(archive_path,"r") as archive, sdpa_kernel_context("math"), study.physics.simulator(task) as env:
        offsets = archive["ep_offset"][:]
        for w in design["weights"]:
            with study.load_model(evaluator,task,w) as model:
                for d in design["draws"]:
                    base, identity = (example,None) if pilot else study.references(design,task,w,d)
                    key = study.name(task,w,d)
                    a,b,c,e = [read(folder/f/(key+".json")) for f in ("world1","world2","branch1","branch2")]
                    for j,entry in enumerate((a,b,c,e)):
                        check(entry["selection"]==selection and entry["attempt"]==1+j%2 and entry["key"]==key,
                              "Different trial state")
                    first,second = a["row"],b["row"]
                    check(c["result"]==e["result"] and study.matched(first,second)==b["comparison"],
                          "Different execution or branches")
                    timing = []
                    for rec in (a,b):
                        row = rec["row"]
                        study.live.validate(row,base,identity)
                        check(len(rec["timing"])==len(row["trace"]["updates"]) and
                              all(0.<=x<float("inf") for period in rec["timing"] for x in period.values()),
                              "Missing or invalid timing")
                        timing.append(rec["timing"])
                    physical = [health.physics(x,archive,offsets,first) for x in (first,second)]
                    controls = c["result"]
                    plans,stats = reference.verify(model,first["trace"]["updates"],controls["updates"],ARMS)
                    rows.extend(verify_physics(env,archive,first,base,plans,controls["episodes"]))
                    diagnostics[key] = dict(derivatives=stats,timing=timing,physics=physical,
                                            bytes=first["trace"]["updates"][0]["bytes"],
                                            second=numerical(controls["updates"],first))
                    print("Rebuilt kernel study",key,flush=True)
            del model
            torch.cuda.empty_cache()
    check(set(diagnostics)==expected and len(rows)==100*len(expected)
          and signatures==bindings(folder,selection,task,expected), "Missing paired cases")
    if not pilot:
        check(study.bind(design["backend"],selection)==design,"Changed during audit")
    path = folder/("audit-"+task+".json")
    study.save(path,dict(selection=selection,receipts=signatures,rows=rows,diagnostics=diagnostics),verify)
    if verify:
        confirm(path,selection,signatures,True)
    print("Verified kernel audit",task,len(rows),len(ARMS),flush=True)


def summarize(entries: list, diagnostics: dict) -> dict:
    variants = {k:np.asarray([v["arms"][k]["success"] for v in entries]) for k in ARMS}
    active = np.asarray([v["live"] for v in entries])
    replanned = np.asarray([v["replanned"] for v in entries])
    score = {}
    for name,y in variants.items():
        steps = np.asarray([v["arms"][name]["stop"] for v in entries])
        check(np.array_equal(active,steps>35) and np.array_equal(replanned,steps>25), "Different opportunities")
        item = dict(success=int(y.sum()), actions=int(steps.sum()), on_live=int(y[active].sum()), relative={})
        if entries[0]["task"]=="tworoom":
            item["after_clamp_vs_direct"] = sum(v["clamped"][name] for v in entries)
        for other in ("direct","adjoint",PRIMARY):
            refs = [v["arms"][name]["change"][other] for v in entries]
            first = np.asarray([v["first"] for v in refs])
            peak = np.asarray([v["peak"] for v in refs])
            mask = first>0
            item["relative"][other] = dict(first={str(k):int(v) for k,v in Counter(first).items()},
                   changed=int(mask.sum()), above_1e_minus_4=int((peak>1.e-4).sum()),
                   both_fail=int((mask & (y==0) & (variants[other]==0)).sum()),
                   same=int((mask & (y==variants[other])).sum()),
                   rescued=int((y>variants[other]).sum()),harmed=int((y<variants[other]).sum()))
        score[name] = item
    keys = [d["second"] for d in diagnostics.values() if d["second"]]
    distribution = {}
    if keys:
        for label in keys[0]:
            distribution[label] = {k:describe(np.concatenate([q[label][k] for q in keys]))
                                   for k in keys[0][label]}
    timings = [v for d in diagnostics.values() for v in d["timing"]]
    wall = {str(j):{k:describe(np.asarray([values[j][k] for values in timings if len(values)>j]))
                    for k in ("plan_ms","feedback_ms")} for j in range(2) if any(len(x)>j for x in timings)}
    return dict(n=len(entries),replanned=int(replanned.sum()),live=int(active.sum()), methods=score,
                updates=distribution,wall=wall,bytes=sorted({v["bytes"]//100 for v in diagnostics.values()}))


def aggregate(folder: Path, design: dict, selection: str, verify: bool) -> None:
    rows,groups,signatures = [],{},{}
    for task in design["tasks"]:
        path = folder/("audit-"+task+".json")
        item = read(path)
        check(item["selection"]==selection and item["receipts"] == bindings(folder,selection,task,
              {study.name(task,w,d) for w,d in product(design["weights"],design["draws"])}),
              "Incomplete audit inputs")
        group = item["rows"]
        check([(v["task"],v["train"],v["draw"],v["slot"]) for v in group]==
              list(product([task],design["weights"],design["draws"],range(100))),"Coverage drift")
        groups[task] = summarize(group,item["diagnostics"])
        rows.extend(group)
        signatures[task] = dict(audit=sha(path), receipt=confirm(path,selection,item["receipts"],False))
    data = paired.Outcomes(np.asarray([r["task"] for r in rows]),np.asarray([r["train"] for r in rows]),
        np.asarray([[r["episode"],r["offset"]] for r in rows]),np.asarray([r["replanned"] for r in rows]),
        {k:np.asarray([r["arms"][k]["success"] for r in rows]) for k in ARMS})
    result = paired.analyze(data,PRIMARY,[k for k in ARMS if k not in ("direct",PRIMARY)])
    if design["backend"]=="mesa":
        check({k:v["live"] for k,v in groups.items()}==dict(tworoom=31,pusht=124,reacher=347,cube=0),
              "Different parent exposure counts")
    check(study.bind(design["backend"],selection)==design, "Changed during aggregation")
    path = folder/"outcomes.json"
    study.save(path,dict(selection=selection,inputs=signatures,by_task=groups,paired=result),verify)
    if verify:
        confirm(path,selection,signatures,True)
    print("Verified kernel aggregate",len(rows),len(ARMS),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--backend",default="mesa",choices=tuple(study.REFERENCE))
    cli.add_argument("--task",choices=(*TASKS,"all"),required=True)
    cli.add_argument("--pilot",type=int)
    cli.add_argument("--selection")
    cli.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    if args.pilot:
        check(args.pilot>0 and args.task=="pusht" and not args.selection and args.backend=="mesa",
              "Pilot must remain isolated")
        verify_task(study.PILOT/str(args.pilot),study.pilot_spec(),"pilot","pusht",True,args.verify)
    else:
        spec = study.bind(args.backend,args.selection)
        if args.task=="all":
            aggregate(study.OUT/args.backend,spec,args.selection,args.verify)
        else:
            check(args.task in spec["tasks"],"Wrong rendering panel")
            verify_task(study.OUT/args.backend,spec,args.selection,args.task,False,args.verify)
