"""Measure the response to a signed path change on the same live prefix."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_object_reference as ref
from analysis.mqr_jepa_intact_audit import TRAIN,check,read
from experiments import mqr_jepa_object_sensitivity as run

control,sha,fit = run.control,run.sha,run.fit
OUT = run.OUT/"response.json"


def verify_predictions(v: dict,d: dict,params: dict,scale: list,response: list) -> float:
    """Independent model evaluation at each perturbed plan, keeping action units explicit."""
    z = v["start"]
    errors = []
    for sign in run.FORKS:
        plan = v["plan_"+sign]
        expected = plan.copy()
        expected -= np.array(scale[0])
        expected /= np.array(scale[1])
        check(np.array_equal(expected.reshape(-1,5,10),d[sign+"_command"]),"Wrong forecast command")
        geometry = ref.inputs(v["cls_late"],d["last"],plan,*response)
        for label in run.READERS:
            k = label if label.startswith("path_") else "ring"
            future = d[sign+"_forecast"] if label=="updated" else v["path"]
            dz = np.diff(np.concatenate([z[:,None],future],axis=1),axis=1)
            guess = ref.forward(params[k],k,geometry,dz)[0][:,-1]
            errors.append(run.checked.close(d[sign+"_"+label],guess,1.e-9,"sensitivity"))
    return max(errors)


def common(slots: dict) -> tuple:
    """Intersection by original slot, not by index within the compacted replan batch."""
    ordered = ("a","ring","opposite")
    for name in ordered:
        s = slots[name]
        check(s.ndim==1 and np.issubdtype(s.dtype,np.integer) and (s>=0).all()
              and np.array_equal(np.unique(s),s),"Unordered replan list")
    keep = np.intersect1d(np.intersect1d(slots["a"],slots["ring"]),slots["opposite"])
    return keep,{k:np.searchsorted(slots[k],keep) for k in ordered}


def tangent(v: np.ndarray,anchor: np.ndarray) -> np.ndarray:
    """Project only the two orientation coordinates on the unit-circle tangent at A."""
    phase = 1.+ref.pair(anchor[:,2:])
    check(np.allclose(abs(phase),1.,atol=1.e-8),"Invalid reference orientation")
    return (ref.pair(v[:,2:])*phase.conj()).imag[:,None]


def split(v: np.ndarray,anchor: np.ndarray) -> dict:
    return dict(joint=v,translation=v[:,:2],direction=v[:,2:],tangent=tangent(v,anchor))


def compare(estimate: np.ndarray,measured: np.ndarray) -> dict:
    """Keep zero-response cases in MSE and expose the directional denominator separately."""
    check(estimate.shape==measured.shape and estimate.ndim==2
          and np.isfinite([estimate,measured]).all(),"Invalid directed response")
    a = np.linalg.norm(estimate,axis=1)
    b = np.linalg.norm(measured,axis=1)
    active = (a>1.e-8)&(b>1.e-8)
    product = (estimate*measured).sum(1)
    cos = product[active]/(a[active]*b[active])
    check((abs(cos)<=1.+1.e-10).all(),"Invalid response angle")
    return dict(n=len(a),both=int(active.sum()),measured=int((b>1.e-8).sum()),estimated=int((a>1.e-8).sum()),
                positive=int((product[active]>0.).sum()),cosine=float(cos.mean()) if len(cos) else None,
                positive_rate=float((product[active]>0.).mean()) if len(cos) else None,
                mse=float(np.square(estimate-measured).mean()) if len(a) else None,
                zero=float(np.square(measured).mean()) if len(a) else None)


def direction(positive: np.ndarray,negative: np.ndarray,goal: np.ndarray) -> dict:
    """Compare four-dimensional goal distances without selecting on motion."""
    a,b = (np.square(v-goal).sum(1) for v in (positive,negative))
    return dict(n=len(a),plus=int((a+1.e-12<b).sum()),minus=int((b+1.e-12<a).sum()),
                tie=int((abs(b-a)<=1.e-12).sum()),
                delta=float((a-b).mean()) if len(a) else None)


def compare_images(v: dict,moments: dict,which: np.ndarray,d: dict,limit: float) -> tuple:
    """Freeze the initial frame, encode each endpoint, and only then take its half difference."""
    initial = v["cls_late"][which]
    valid = ref.valid(initial)
    poses = {}
    for name,frames in moments.items():
        valid &= ref.valid(frames,False)
        poses[name] = ref.relative(initial,frames[:,None])[0][:,0]
    g = v["goal_cls_late"][which]
    goal = ref.relative(initial,g[:,None])[0][:,0]
    target = ref.valid(g,False)
    p,q = poses["ring"],poses["opposite"]
    measured = .5*(p-q)
    # Centering leaves the same equivalence class of x under the path projection.
    x = v["ring_command"][which,:20:5].reshape(len(which),8)/limit
    estimate = np.einsum("nkd,nd->nk",v["ring_derivative"][which],x)
    output = dict(anchor=poses["a"],positive=p,negative=q,measured=measured,jacobian=estimate,
                  goal=goal,target=target)
    for label in run.READERS:
        output[label] = .5*(d["ring_"+label][which]-d["opposite_"+label][which])
    return {k:x[valid] for k,x in output.items()},int(valid.sum())


def batch_control(v: dict,after: dict,which: np.ndarray,slots: dict) -> dict:
    """Quantify numerical re-batching drift among identical first paths on the common cohort."""
    stats = {}
    for a,b in (("ring","opposite"),("a","ring")):
        same = (v["plan_"+a][which]==v["plan_"+b][which]).all((1,2))
        x,y = after[a],after[b]
        ia,ib = slots[a][same],slots[b][same]
        check(np.array_equal(x["prefix"][:,which[same]],y["prefix"][:,which[same]]),
              "Identical command yielded different physics")
        qty = stats[a+"_vs_"+b] = dict(same=int(same.sum()))
        for k in ("cls_late","start","nominal"):
            diff = abs(x[k][ia].astype(float)-y[k][ib]) if len(ia) else np.empty((0,1))
            qty[k] = dict(changed=int((diff>0).any(tuple(range(1,diff.ndim))).sum()),
                          peak=float(diff.max(initial=0.)))
    return stats


def sample(key: str,receipt: str,data: dict,parameters: dict,response: list) -> tuple:
    case = run.checked.case_receipt(key,receipt)
    cache = control.CACHE/key
    v = fit.retrieve(cache/"initial.npz",case["first"])
    d = fit.retrieve(run.CACHE/(key+".npz"),data)
    error = verify_predictions(v,d,parameters,case["scale"],response)
    rows = {}
    for name in ("a",*run.FORKS):
        arrays = case["groups"][name]["arrays"]
        rows[name] = fit.retrieve(cache/("after_"+name+".npz"),arrays)
    idx,positions = common({k:a["slots"] for k,a in rows.items()})
    check((idx<len(v["start"])).all(),"Unexpected replan membership")
    measured = {k:rows[k]["cls_late"][s] if len(s) else np.zeros((0,2,9)) for k,s in positions.items()}
    values,count = compare_images(v,measured,idx,d,case["limit"])
    return values,dict(total=len(v["start"]),common=len(idx),visible=count,error=error,
                       batch=batch_control(v,rows,idx,positions))


def summarize(rows: list) -> dict:
    all_values = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    mask = all_values["target"]
    stats = direction(*(all_values[k][mask] for k in ("positive","negative","goal")))
    target = split(all_values["measured"],all_values["anchor"])
    summaries = {}
    for k in ("jacobian",*run.READERS):
        parts = split(all_values[k],all_values["anchor"])
        summaries[k] = {p:compare(v,target[p]) for p,v in parts.items()}
    # Secondary directional comparison on the identical rows for all methods.
    joint = np.logical_and.reduce([np.linalg.norm(all_values[k],axis=1)>1.e-8
                                    for k in ("measured","jacobian",*run.READERS)])
    restricted = {k:compare(all_values[k][joint],all_values["measured"][joint])
                  for k in ("jacobian",*run.READERS)}
    return dict(common_visible=len(mask),target=stats,estimates=summaries,intersection=restricted)


def audit(verify: bool) -> None:
    signed = run.OUT/"forecasts.json"
    book = read(signed)
    table,receipts = run.inventory(book["gpu"])
    trained = run.study.records(book["gpu"])
    response = run.study.motion.inputs()["coefficients"]["boundary"]
    check(book["design"]==run.design() and set(book["cells"])==set(table),"Invalid sensitivity receipts")
    records = {k:[] for k in run.checked.physical.PANELS}
    panels,checks = {},{}
    for w in TRAIN:
        params = {k:run.study.parameters(w,k,trained)[1] for k in ("ring","path_ring","path_fifo")}
        pieces = {k:[] for k in records}
        for k,m in sorted(table.items()):
            if m["weight"]!=w:
                continue
            item,checks[k] = sample(k,receipts[k],book["cells"][k],params,response)
            pieces[m["panel"]].append(item)
            records[m["panel"]].append(item)
        panels[str(w)] = {k:summarize(v) for k,v in pieces.items()}
        print("Reconstructed path direction",w,flush=True)
    summary = {k:summarize(v) for k,v in records.items()}
    check(read(signed)==book and run.design()==book["design"],"Changed sensitivity inputs")
    run.study.clips.save(OUT,dict(source=sha(signed),checks=checks,weights=panels,summary=summary),verify)
    print("Verified opposite directions",len(checks),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    audit(cli.parse_args().verify)
