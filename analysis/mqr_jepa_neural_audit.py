"""Separate neural execution failures from high-level history errors.

Recompute commands and feedback summaries at six fixed development draws.
The unit for uncertainty is a fitted seed. Paired actions and repeated
controls at the same physical start are never treated as new replications.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_innovation_audit as innovation
from analysis.mqr_jepa_intact_audit import check,read
from experiments import mqr_jepa_neural_memory as learn

options = learn.options
low = options.low
OUTPUT = low.OUT/"summary.json"
BLOCKS = {"T1":("T1","tests","t1_paired_eval"),"L96":("T2","tests","t2_eval_L96"),
          "S4":("T3","tests","S4_eval"),"S2_before":("T3","before_feedback","S2_revisit")}


def block_key(endpoint: str) -> str:
    _,kind,name = BLOCKS[endpoint]
    return name+"_eval" if kind=="before_feedback" else name


def choice(arm: dict, endpoint: str) -> np.ndarray:
    suite,kind,name = BLOCKS[endpoint]
    return innovation.bits(arm[suite][kind][name]["positive"],96).astype(np.int64)


def physical_check(data: dict, meta: dict, snapshots: dict, info: dict, tape: dict) -> dict:
    total,steps,exposure = Counter(),0,0
    for k,item in info["blocks"].items():
        v = low.subset(data,k)
        b = low.subset(snapshots,k)
        check(item["summary"]==options.describe(v,b),"Different environment outcomes")
        total.update(item["summary"])
        act = v["actions"]
        check(act.shape==(meta["blocks"][k]["n"],2,75,2) and act.dtype==np.float32,
              "Different action budget or layout")
        n = v["duration"]
        mask = np.arange(75)<n[...,None]
        check(np.isfinite(act[mask]).all() and np.max(np.linalg.norm(act[mask],axis=1))<1.00001
              and np.all(act[~mask]==0.),"Malformed motor command")
        paired = meta["blocks"][k]["split"]=="eval"
        check(item["paired"]==paired,"Wrong split")
        if paired:
            low.paired_physics(b)
            check(np.array_equal(tape[k+".pairs"][::2],tape[k+".pairs"][1::2]),"Changed pairing")
            common = low.check_common(act,n)
            check(common==item["common_steps"],"Changed live prefix")
            steps += common
            exposure += len(n)
    check(dict(total)==info["totals"] and exposure==1056,"Missing trajectories")
    return dict(total,identical_pair_steps=steps)


def decision_metrics(positive: np.ndarray, block: dict, truth: np.ndarray) -> dict:
    """Choose the neural outcomes only after committing the sign."""
    ids = np.arange(len(truth))
    side = positive.astype(int)
    check(positive.shape==truth.shape==(96,) and np.array_equal(truth[::2],1-truth[1::2]),
          "Expected 48 opposite pairs")
    correct = side==truth
    yn = block["success"][ids,side]
    wall = block["wall"][ids,side]
    sent = block["delivered"][ids,side]
    return dict(n=len(ids),correct=int(correct.sum()),success=int(yn.sum()),
                correct_success=int((yn&correct).sum()),right_failed=int((~yn&correct).sum()),
                wrong_success=int((yn&~correct).sum()),walls=int(wall.sum()),delivered=int(sent.sum()),
                both=int(yn.reshape(-1,2).all(1).sum()),both_correct=int(correct.reshape(-1,2).all(1).sum()))


def contrast(a: np.ndarray, b: np.ndarray) -> dict:
    return {"n":len(a),"rescued":int((a&~b).sum()),"harmed":int((b&~a).sum()),
            "same":int((a==b).sum())}


def fixed_choice(v: dict, alt: dict, side: np.ndarray) -> dict:
    idx = np.arange(len(side)),side
    left,right = v["success"][idx],alt["success"][idx]
    n = np.minimum(v["duration"][idx],alt["duration"][idx])
    live = np.arange(75)<n[:,None]
    delta = np.linalg.norm(v["actions"][idx]-alt["actions"][idx],axis=2)
    changed = ((delta>0)&live).any(1)
    check(not np.any(~changed & ((left!=right)|(v["duration"][idx]!=alt["duration"][idx]))),
          "Different outcomes without an action change")
    return dict(contrast(left,right),primary=int(left.sum()),other=int(right.sum()),changed=int(changed.sum()),
                significant_motion=int(((delta>1e-4)&live).any(1).sum()))


def seed_report(seed: int, *, provisional: bool = False) -> dict:
    arrays,meta = low.starts.tape.load(low.starts.tape.TAPES,seed,require_reference=not provisional)
    snapshots,inputs = low.starts.load(seed)
    probe = read(low.OUT/f"probe-{seed}.json")
    check(probe["seed"]==seed and probe["sources"]==low.sources() and inputs["sha256"]==probe["starts"],
          "Changed reachability probe")
    legacy = read(learn.stable.DEST/f"innovation-{seed}.json")["arms"]["confirmed"]
    physical,arms,performance,reuse = {},{},{},{}
    fingerprints = {}
    actuator = {}
    for mode in low.policy.MODES:
        record = learn.path(seed,mode)
        track = read(record)
        data,info = options.load(seed,mode)
        fingerprints[mode] = sha256(record.read_bytes()).hexdigest()
        check(track["mode"]==mode and track["sources"]==learn.sources(seed,mode)
              and info["model"]==track["model"]==options.frozen(seed,mode).fingerprint(),"Unmatched options")
        actuator[mode] = physical_check(data,meta,snapshots,info,arrays)
        physical[mode] = data
        check(set(track["arms"])==(set(learn.ARMS) if mode=="jepa" else {"confirmed"}),"Missing controls")
        for k,r in track["arms"].items():
            name = k if mode=="jepa" else "executor_"+mode
            arms[name] = r
            rule = k if k in ("success_only","all_failures") else "standard"
            table = learn.feedback(arrays,data,meta["blocks"],rule)
            scores,used = innovation.assess({**arrays,**table},r)
            performance[name],reuse[name] = scores,used
    innovation.check_reservation(arms["confirmed"],arms["preallocated"])
    primary = arms["confirmed"]
    pairings = {k:innovation.compare(primary,r) for k,r in arms.items() if not k.startswith("executor_")}
    panels = {}
    for title in BLOCKS:
        stage = block_key(title)
        truth = (snapshots[stage+".true_goal_xy"][:,1]>0).astype(int)
        low_levels = {k:low.subset(d,stage) for k,d in physical.items()}
        main = low_levels["jepa"]
        methods = {}
        for name,r in arms.items():
            selected = choice(r,title)
            mode = name.removeprefix("executor_") if name.startswith("executor_") else "jepa"
            q = decision_metrics(selected,low_levels[mode],truth)
            check(q["success"]==performance[name][title],"Scoring disagrees with physical table")
            methods[name] = q
        signs = choice(primary,title)
        old = choice(legacy,title)
        control = dict(oracle=truth,positive=np.ones(96,int),negative=np.zeros(96,int),
                       old_servo_choices=old)
        methods.update({k:decision_metrics(v,main,truth) for k,v in control.items()})
        fixed = {k:fixed_choice(main,d,signs) for k,d in low_levels.items() if k!="jepa"}
        for tag,decision in (("primary",signs),("old",old)):
            servo = arrays[stage+".outcomes"][np.arange(96),decision,0]
            neural = main["success"][np.arange(96),decision]
            fixed["servo_"+tag] = dict(contrast(neural,servo),primary=int(neural.sum()),other=int(servo.sum()))
        panels[title] = dict(choices=methods,low_level=fixed)
    return dict(scores=performance,reuse=reuse,paired=pairings,panels=panels,physical=actuator,
                files=fingerprints,probe=probe["arms"])


def stats(values: list[int], denom: int) -> dict:
    delta = np.asarray(values,dtype=np.int64)
    check(len(delta)==6,"Six paired development seeds required")
    flips = np.asarray(list(product((-1,1),repeat=len(delta))))
    values = np.random.default_rng(44505).choice(delta,size=(20000,len(delta))).mean(1)/denom
    return {"counts":delta.tolist(),"difference":float(delta.mean()/denom),
            "percentile_95":np.quantile(values,[.025,.975]).tolist(),
            "p_two":float(np.mean(np.abs(flips@delta)>=abs(delta.sum())))}


def pooled(values: list[dict]) -> dict:
    """Sum integer count leaves and retain keys even when the sum is zero."""
    first = values[0]
    check(all(set(v)==set(first) for v in values),"Missing summaries")
    return {k:(pooled([r[k] for r in values]) if isinstance(v,dict) else int(sum(r[k] for r in values)))
            for k,v in first.items()}


def report() -> dict:
    records = {str(s):seed_report(s) for s in options.SEEDS}
    rows = list(records.values())
    totals = {k:pooled([r[k] for r in rows]) for k in ("scores","panels","physical","paired")}
    totals["reuse"] = {k:{field:int(sum(r["reuse"][k][field] for r in rows))
                         for field in ("inactive_n","hits","same_versions","strict","strict_hits","versions",
                                       "live_first_equal","first_online_hit")} for k in rows[0]["reuse"]}
    totals["probe"] = {m:{k:sum(r["probe"][m][k] for r in rows) for k in
                           ("n","successes","walls","contacts","steps")} for m in low.policy.MODES}
    contrasts = {}
    for title in BLOCKS:
        field,n = ("both",48) if title=="T1" else ("success",96)
        for name in ("sum","fifo","short_fifo","clear_128","confirmed_distilled","shared","two_slots"):
            vals = [r["panels"][title]["choices"] for r in rows]
            contrasts[title+"_vs_"+name] = stats([v["confirmed"][field]-v[name][field] for v in vals],n)
        for name in ("no_prediction","no_error","bc"):
            vals = [r["panels"][title]["low_level"][name] for r in rows]
            contrasts[title+"_fixed_side_vs_"+name] = stats([v["primary"]-v["other"] for v in vals],96)
    order = sorted(contrasts,key=lambda k:contrasts[k]["p_two"])
    bound = 0.
    for i,k in enumerate(order):
        bound = min(1.,max(bound,contrasts[k]["p_two"]*(len(order)-i)))
        contrasts[k]["p_holm"] = bound
    return dict(scope="exploratory_neural_p0_development",results=records,totals=totals,
                contrasts=contrasts,source=sha256(Path(__file__).read_bytes()).hexdigest())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    result = report()
    low.write(OUTPUT,result,args.verify)
    for title,part in result["totals"]["panels"].items():
        print(title,part["choices"]["confirmed"],part["low_level"]["no_prediction"])
    print("Verified",len(result["results"]),"development seeds")
