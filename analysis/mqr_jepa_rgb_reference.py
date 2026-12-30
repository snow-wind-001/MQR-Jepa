"""Post-hoc null and inertia controls on the already evaluated short-training PushT starts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_rgb_control as study
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_predictor_source_signs import flips

run,sha,replay = study.run,study.sha,study.replay
SOURCE = "0907027db129fe3900dda3bd0263cb5c4a627eebe43b08e2be3467890e43592b"
BASES = ("zero","last","block")


def commands(past: np.ndarray) -> dict:
    """No visual observation or implicit label. Repeat the actual history indefinitely or send zero."""
    if past.shape!=(100,5,2) or past.dtype!=np.float32 or not np.isfinite(past).all():
        raise ValueError("Unaligned prior")
    return dict(zero=np.zeros((100,50,2),dtype=past.dtype),
                last=np.repeat(past[:,-1:],50,axis=1),block=np.tile(past,(1,10,1)))


def pair(y: np.ndarray, ref: np.ndarray) -> dict:
    d = y-ref
    return dict(saved=int((d>0).sum()), lost=int((d<0).sum()), net=int(d.sum()),
                weights=d.sum(1).tolist(),p=flips(d.sum(0).tolist())["p"],ci=replay.contrast(d)["interval"])


def roll(pool, archive, row: dict, table: dict, independent: bool, reference: list) -> list:
    origins = row["origins"]
    view = run.restricted.selected(archive,origins)
    rgb,goal,private,past = (replay.reconstruct if independent else run.physical.camera.inputs)(view,origins)
    call = row["arms"]["intact"]["receipt"]["calls"][0]
    check((digest(past),digest(rgb),digest(goal))==(call["preceding"],call["rgb"],call["goal"]),
          "Different policy inputs")
    results = [dict(source=e,start=t,draw=table["draw"],slot=j,arms={}) for j,(e,t) in enumerate(origins)]
    for k,seq in commands(past).items():
        if independent:
            jobs = []
            for i,(state,g) in enumerate(private):
                item = reference[i]["arms"][k]
                u = seq[i,:item["stop"]]
                jobs.append((state,g,table["draw"]+i,u,item["success"]))
            for i,(_,state,residual,_) in enumerate(pool.map(replay.play,jobs,chunksize=4)):
                n = len(jobs[i][3])
                hand,box,angle = residual
                y = int(hand**2+box**2<400 and angle<np.pi/9)
                results[i]["arms"][k] = dict(success=y,stop=n,final=digest(state),issued=digest(seq[i,:n]))
        else:
            jobs = [(s,table["draw"]+i,seq[i]) for i,s in enumerate(private)]
            for i,(n,won,state,_) in enumerate(pool.map(run.physical.simulate,jobs,chunksize=4)):
                results[i]["arms"][k] = dict(success=int(won),stop=n,final=digest(state[-1]),issued=digest(seq[i,:n]))
    return results


def report(groups: dict, rows: dict) -> dict:
    result = {}
    for p,panel in groups.items():
        by_id = {(r["source"],r["weight"]):r for r in rows[p]}
        check(len(panel)==len(set(r["source"] for r in panel))==600 and len(by_id)==1800,
              "Unmatched panels")
        learned = {}
        for w in TRAIN:
            for r in panel:
                q = by_id[(r["source"],w)]
                check(all(q[k]==r[k] for k in ("start","slot","draw")),"Changed source order")
                for method,val in q["arms"].items():
                    learned.setdefault(method,[]).append(val["success"])
        result[p] = {}
        for k in BASES:
            t = np.array([v["arms"][k]["stop"] for v in panel])
            hits = np.array([v["arms"][k]["success"] for v in panel])
            score = dict(success=int(hits.sum()),first=int((t==1).sum()),early=int((t<=25).sum()))
            score["paired"] = {m:pair(np.array(x).reshape(3,-1),hits[None]) for m,x in learned.items()}
            result[p][k] = score
    return result


def main(args) -> None:
    import h5py
    import hdf5plugin  # noqa: F401

    source = run.OUT/"outcomes.json"
    check(sha(source)==SOURCE and read(source.with_suffix(".verified.json"))==dict(record=SOURCE),
          "Unverified short-budget study")
    prior = read(source)
    book = read(run.OUT/"receipts.json")
    check(prior["receipt"]==sha(run.OUT/"receipts.json") and book["design"]==sha(run.OUT/"design.json"),
          "Unverified source dates")
    table = read(run.OUT/"design.json")["table"]
    target = run.OUT/"null_controls.json"
    previous = read(target)["cells"] if args.verify else {}
    output,groups = {},{k:[] for k in prior["records"]}
    with h5py.File(run.fit.clips.SOURCE,"r") as archive, \
            ProcessPoolExecutor(args.workers,mp_context=get_context("spawn")) as pool:
        for k,data in book["cells"].items():
            if data["weight"]!=0:
                continue
            observed = roll(pool,archive,data,table[k],args.verify,previous.get(k,[]))
            output[k] = observed
            groups[table[k]["panel"]].extend(observed)
            print("Replayed nonvisual policies",k,flush=True)
    check(len(output)==12,"Missing resets")
    run.forecast.seal(target,dict(source=SOURCE,code=sha(Path(__file__)),cells=output,
                                 panels=report(groups,prior["records"])),args.verify)
    print("Verified nonvisual controls",len(output),len(BASES),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    main(parser.parse_args())
