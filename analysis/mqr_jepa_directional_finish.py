"""Join irrevocable first-stage choices to independently replayed suffixes, retaining all rows."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_directional_memory as prefix
from analysis.mqr_jepa_intact_audit import TASKS, TRAIN, check, digest, read
from experiments import mqr_jepa_secant_finish as finish

INDEX, sha, sim = prefix.INDEX, finish.sha, finish.sim


def bound(args) -> tuple:
    root,cache,_,_ = prefix.bound(args)
    opts = argparse.Namespace(task=args.task,pilot=int(bool(args.pilot)),nvidia=False)
    dest,raw = finish.roots(opts)
    cfg,first_cache,book,_,_,_ = finish.context(opts)
    source = read(root/"outcomes.json")
    labels = read(dest/"submitted.json")
    cert = read(dest/"audit.json")
    check(source["choices"]==sha(root/"choices.json") and source["summary"]["names"]==list(INDEX)
          and finish.design(opts)==read(dest/"design.json") and labels["design"]==sha(dest/"design.json")
          and cert["submitted"]==sha(dest/"submitted.json")
          and cfg["weights"].keys()==labels["batches"].keys()==cert["batches"].keys(),
          "First and second panels do not match")
    if not args.pilot:
        for folder,key in ((root,"outcomes"),(dest,"submitted"),(dest,"audit")):
            check(read(folder/(key+".verified.json"))==dict(record=sha(folder/(key+".json"))),
                  "Unverified continuation or predictions")
    files = (Path(__file__),Path(prefix.__file__),Path(finish.__file__),
             ROOT/"test_mqr_jepa_directional_finish.py", ROOT/"analysis/mqr_jepa_directional_finish_protocol.md")
    spec = dict(task=args.task,first=sha(root/"outcomes.json"),finish=sha(dest/"audit.json"),
                code={str(f.relative_to(ROOT)):sha(f) for f in files})
    return root,cache,spec,cfg,first_cache,book,raw,labels


def altered(data: dict, shift: int, name: str) -> np.ndarray:
    stop = np.minimum(data["stop"][:,:5],data["stop"][:,:1])
    difference = np.any(data[name][:,:5]!=data[name][:,:1],axis=-1)
    return (difference & (shift+np.arange(1,26)<=stop[...,None])).any(-1)


def join(early: dict, second: dict, choice: np.ndarray) -> dict:
    """Map the five independent prefix batches to each policy's own decision."""
    success = second["success"][:,:5]
    stop = second["stop"][:,:5]
    hit = early["success"]
    check(choice.shape[0]==len(success) and choice.ndim==2 and (choice[:,0]==0).all()
          and np.issubdtype(choice.dtype,np.integer) and ((choice>=0)&(choice<5)).all()
          and np.array_equal(hit,stop<=25) and np.array_equal(hit,~second["active"][:,:5])
          and np.array_equal(early["stop"],np.minimum(stop,25))
          and success[hit].all() and np.all(success|(stop==50)) and np.all((stop>=1)&(stop<=50)),
          "Wrong plan, early success, or deadline")
    select = lambda t: np.take_along_axis(t,choice,axis=1)
    return dict(before=select(hit),success=select(success),stops=select(stop),
                available=success,choices=choice,
                first_sent=select(altered(early,0,"sent")),last_sent=select(altered(second,25,"sent")),
                first_effective=select(altered(early,0,"effective")),
                last_effective=select(altered(second,25,"effective")))


def accounting(rows: dict) -> dict:
    early = rows["before"].astype(int)
    late = rows["success"].astype(int)
    check((late>=early).all() and np.array_equal(late,np.take_along_axis(rows["available"],rows["choices"],1)),
          "Impossible stage transition")
    controls = {}
    for j,name in enumerate(INDEX):
        pre,post = early[:,j]-early[:,0],late[:,j]-late[:,0]
        table = np.zeros((3,3),int)
        np.add.at(table,(pre+1,post+1),1)
        check(not table[0,2] and not table[2,0],"Previously won trial lost its own hit")
        controls[name] = dict(first=int(early[:,j].sum()),final=int(late[:,j].sum()),transition=table.tolist(),
                              by_weight={str(w):int(late[rows["weight"]==w,j].sum()) for w in TRAIN},
                              **{k:int(rows[k][:,j].sum()) for k in
                                 ("first_sent","last_sent","first_effective","last_effective")})
    return dict(n=len(early),oracle=int(rows["available"].any(1).sum()),controls=controls)


def score(args) -> None:
    root,cache,spec,cfg,first_cache,first,raw,last = bound(args)
    report = read(root/"outcomes.json")
    selected = prefix.paired.unpack(cache/"outcomes.npz",report["outcomes"])
    parts = []
    lo = 0
    for key,weight,s in finish.src.batches(bool(args.pilot)):
        if not args.pilot and not key.startswith("diagnostic-"):
            continue
        view = slice(lo,lo+16)
        x = finish.plan.get(first_cache/(key+".npz"),first["batches"][key]["arrays"],
                            ("success","stop","sent","effective"))
        y = finish.plan.get(raw/(key+".npz"),last["batches"][key]["arrays"],
                            ("success","stop","active","sent","effective"))
        check(np.array_equal(selected["origin"][view],cfg["origins"][s])
              and np.all(selected["weight"][view]==weight)
              and np.array_equal(selected["available"][view],x["success"])
              and np.array_equal(selected["stop"][view],x["stop"])
              and last["batches"][key]["prefix"]==digest(x["sent"]),"Mismatched sources")
        parts.append(join(x,y,selected["action"][view]))
        lo += 16
    rows = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    rows.update(weight=selected["weight"],origin=selected["origin"])
    check(np.array_equal(rows["before"],selected["success"]) and lo==len(set(rows["origin"][:,0]))==
          (16 if args.pilot else 768),"Mismatched submitted outcomes")
    stats = accounting(rows)
    if not args.pilot:
        stats["contrasts"] = prefix.compare(*prefix.effects(
            rows["success"],rows["weight"],613859+list(TASKS).index(args.task)))
    sim.write(root/"continuation.json",dict(spec=spec,stats=stats,
              arrays=sim.store(cache/"continuation.npz",rows,args.verify)),args.verify)
    print("Verified fixed first-choice follow-up",args.task,lo,flush=True)


def aggregate(verify: bool) -> None:
    tasks,receipts,differences,draws = {},{},[],[]
    for task in TASKS:
        root,cache,spec,*_ = bound(argparse.Namespace(task=task,nvidia=False,pilot=0))
        record = read(root/"continuation.json")
        receipts[task] = sha(root/"continuation.json")
        check(record["spec"]==spec and read(root/"continuation.verified.json")==dict(record=receipts[task]),
              "Single-pass continuation")
        rows = prefix.paired.unpack(cache/"continuation.npz",record["arrays"])
        d,s = prefix.effects(rows["success"],rows["weight"],613859+list(TASKS).index(task))
        tasks[task] = accounting(rows)
        check(record["stats"]==dict(**tasks[task],contrasts=prefix.compare(d,s)),"Incorrect follow-up effects")
        differences.append(d)
        draws.append(s)
    contrasts = prefix.compare(np.concatenate(differences),np.mean(draws,0))
    order = sorted(prefix.FAMILY,key=lambda k:contrasts[k]["p"])
    adj = np.maximum.accumulate([(len(order)-i)*contrasts[k]["p"] for i,k in enumerate(order)]).clip(0.,1.)
    counts = {k:[sum(t["controls"][k][v] for t in tasks.values()) for v in ("first","final")] for k in INDEX}
    sim.write(finish.src.OUT/"continuation.json",dict(tasks=tasks,counts=counts,origins=3072,receipts=receipts,
              contrasts=contrasts,holm=dict(zip(order,adj.tolist(),strict=True))),verify)
    print("Verified all first-choice continuations",flush=True)


if __name__=="__main__":
    args = prefix.run.options(__doc__,True)
    if args.task=="all":
        aggregate(args.verify)
    else:
        score(args)
