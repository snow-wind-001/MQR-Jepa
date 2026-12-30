"""Recompute all E1 replan gains and actor intents independently in NumPy."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import audit, paired, read, check
from analysis.mqr_jepa_intact_effects import compare
from analysis.mqr_jepa_intact_features import unpack
from experiments.mqr_jepa_intact_eval import write_json, DEFAULT_HOME


def axis(first: np.ndarray, mode: str) -> np.ndarray:
    """Recover the direction with a sequence of 2D rotations in [D+1]."""
    h = np.zeros(first.shape[1]+1)
    h[-1] = 1.
    delta = np.diff(first[[0,2,3,4,5,6]],axis=0)
    scale = max(np.linalg.norm(first[1]-first[0]),1e-6)/np.sqrt(5.)
    for j in ((0,2,1,3,4) if mode=="replan_swap" else range(5)):
        step = delta[j]
        norm = np.linalg.norm(step)
        if norm <= 0.:
            continue
        theta = np.arctan2(norm,scale)
        u = step/norm
        if mode=="replan_sum":
            h[:-1] += np.sin(theta)*u
        else:
            a = h[:-1].dot(u)
            b = h[-1]
            h[:-1] += ((np.cos(theta)-1.)*a+np.sin(theta)*b)*u
            h[-1] = np.cos(theta)*b-np.sin(theta)*a
    if mode!="replan_sum":
        check(abs(np.linalg.norm(h)-1.) < 1e-12, "Reference path drifted")
    v = h[:-1]
    if mode=="replan_endpoint":
        v = first[-1]-first[0]
    elif mode=="replan_observed":
        v = first[1]-first[0]
    return v/np.linalg.norm(v) if np.linalg.norm(v)>1e-6 else np.zeros_like(v)


def reconstruct(first: np.ndarray, second: np.ndarray, before: np.ndarray,
                config: dict) -> tuple[float,np.ndarray]:
    """Only first-plan endpoints and t=25 observations determine adaptation."""
    mode = config["mode"]
    h = axis(first,mode)
    e = first[-1]-second[0] if mode!="replan_observed" else second[1]-first[0]
    r = second[1]-second[0]
    check(np.allclose(first[1],second[1],rtol=1e-4,atol=1e-4), "Goal encoding changed")
    denom = e@e+r@r
    c = np.clip(2*e.dot(r)/denom,0.,1.) if denom>1e-12 else 0.
    if mode=="replan_fixed":
        c = float(r@r>1e-12)
    part = before if mode=="replan_scalar" else np.outer(before@h,h)
    direction = -1. if mode=="replan_reverse" else 1.
    return float(c), before+direction*config["gain"]*c*part


def check_sources(r: dict, home: Path) -> None:
    src = r["adapter"]["sources"]
    check(set(src)=={"mqr/jepa/intact_replan.py","experiments/mqr_jepa_intact_replan.py"},
          "Incomplete extension provenance")
    roots = [ROOT]
    if r["split"]=="dev":
        roots.append(home/"source/replan-v1")
    check(any(all((base/k).is_file() and sha256((base/k).read_bytes()).hexdigest()==v
                  for k,v in src.items()) for base in roots), "Replan source changed")


def draw(direct: dict, identity: dict, row: dict, home: Path) -> dict:
    paired(direct,identity)
    result = paired(direct,row)
    check_sources(row,home)
    plans = row["trace"]["plans"]
    check(not any(k in plans[0] for k in ("before","after","agreement")), "Premature feedback")
    if len(plans)==1:
        return {**result,"slot_gain":[],"active_each_block":[0]*5,"max_intent_error":0.}
    item = plans[1]
    slots = item["slots"]
    x,y = identity["trace"]["identity_latents"]
    prior = unpack(x,row["n_eval"])[slots]
    now = unpack(y,len(slots))
    before = np.asarray(item["before"],float).transpose(1,0,2)
    after = np.asarray(item["after"],float).transpose(1,0,2)
    check(before.shape==after.shape==(len(slots),5,192) and np.isfinite(after).all(),
          "Invalid actor trace")
    check(np.allclose(before[:,0],now[:,1]-now[:,0],rtol=1e-4,atol=1e-5),
          "Wrong initial intent or slot")
    expected = [reconstruct(x,y,v,row["adapter"]) for x,y,v in zip(prior,now,before)]
    correct = np.stack([v for _,v in expected])
    check(np.allclose([c for c,_ in expected],item["agreement"],atol=2e-6,rtol=1e-5)
          and np.allclose(correct,after,atol=1e-5,rtol=1e-5), "Incorrect intent correction")
    delta = np.linalg.norm(after-before,axis=2)
    rel = delta/np.maximum(np.linalg.norm(before,axis=2),1e-12)
    check(np.max(rel) <= row["adapter"]["gain"]+1e-5, "Gain bound")
    check(item["nonzero_updates"]==int(np.sum(delta[:,0]>0)), "First intervention count")
    return {**result, "slot_gain":item["agreement"], "active_each_block":(delta>0.).sum(0).tolist(),
            "active_any_block":int((delta>0.).any(1).sum()), "relative_change":rel.tolist(),
            "max_intent_error":float(np.max(np.abs(correct-after)))}


def report(folder: Path, home: Path) -> dict:
    audit(folder,home)
    out = {}
    for path in sorted(folder.glob("*-s*-e*-direct.json")):
        key = path.stem.removesuffix("-direct")
        ids = read(folder/f"{key}-identity.json")
        direct = read(path)
        rows = {r["mode"]:r for r in (read(p) for p in folder.glob(f"{key}-replan_*.json"))}
        check("replan_ring" in rows,"No primary replan arm")
        cells = {k:draw(direct,ids,r,home) for k,r in rows.items()}
        comparisons = {k:compare(rows["replan_ring"],r) for k,r in rows.items() if k!="replan_ring"}
        out[key] = {"controls":comparisons,"draws":cells}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--home",type=Path,default=DEFAULT_HOME)
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    result = report(args.folder,args.home)
    target = args.folder/"replan_replay.json"
    if target.exists() or args.verify:
        check(read(target)==result,"Replay changed")
    else:
        write_json(target,result)
    for k,v in result.items():
        r = v["draws"]["replan_ring"]
        print(k,r["replanned"],r["active_each_block"],r["rescued"],r["harmed"],r["max_intent_error"])


if __name__=="__main__":
    main()
