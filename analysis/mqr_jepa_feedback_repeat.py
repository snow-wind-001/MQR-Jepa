"""Verify each response, native first hit and cluster-weighted intervention on reused inputs."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_contact_feedback as audit
from analysis import mqr_jepa_contact_repeat as stats
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_feedback_repeat as run

dev, fit, fb, sha = run.dev, run.fit, run.fb, run.sha
ref, play = audit.ref, audit.replay
BASELINES = dict(published=(299,695,815,826,788), novel=(2400,5624,6556,6628,6379))


def commitment(root: Path, key: str, record: dict) -> None:
    check(set(record["arms"])==set(fb.ARMS), "Incomplete intervention set")
    previous = dict(origins=record["origins"],first=record["first"])
    for stage,token in (("first","commit"),("second","decision")):
        path = root/stage/(key+".json")
        check(sha(path)==record[token] and read(path)==previous, "Commitment or ordering changed")
        if stage=="first":
            previous.update(commit=record[token],second=record["second"])


def cell(model,nets,archive,pool,key,meta,folder,cache,book) -> tuple:
    path = folder/"cells"/(key+".json")
    check(sha(path)==book["cells"][key],"Altered repeat cell")
    row = read(path)
    commitment(folder,key,row)
    old,initial,issued,scale,unit,location = run.origin(key,meta)
    starts = old["origins"]
    check(row["origins"]==starts and row["arms"]["late"]==old["arms"]["joint"]
          and row["arms"]["nominal"]==old["arms"]["joint_only"], "Changed historical methods")
    left,right = [fit.retrieve(cache/key/(n+".npz"),row[n]) for n in ("first","second")]
    a,g,private,history = play.reconstruct(dev.joint.restricted.selected(archive,starts),starts)
    before,after = old["prefixes"]["joint"]["calls"]
    prefix = fit.retrieve(location/"after_joint.npz",old["prefixes"]["joint"]["after"])
    slots = prefix["slots"]
    past = issued[slots,-5:]
    check(np.array_equal(issued,left["issued"]) and digest(a)==before["rgb"] and digest(g)==before["goal"]
          and digest(history)==before["issued"] and digest(past)==after["issued"]
          and digest(g[slots])==after["goal"] and digest(prefix["commands"])==after["plan"]
          and np.array_equal(dev.joint.inverse_transform(prefix["commands"],scale),right["nominal"]),
          "Unpaired observations")
    coeff = run.base.motion.inputs()["coefficients"]
    limit,_ = audit.controls.patch.validate_plan(prefix,"late",past,right["nominal"],right["late"],coeff,{},unit)
    alpha = ref.dream(model,initial["start"],issued,scale,left["path"])
    beta = ref.dream(model,prefix["start"],right["late"],scale,right["path"])
    checks = {}
    for name,spec in fb.METHODS.items():
        checks[name] = ref.check_method(name,nets[spec.model],initial["cls_late"],history[:,-1],issued,
                                        prefix["cls_late"],prefix["goal_cls_late"],slots,left,right,alpha,beta,
                                        coeff["boundary"],unit)
    native, errors = {}, {}
    for name in ("late","nominal",*fb.METHODS):
        result = fit.retrieve(cache/key/(name+".npz"),row["arms"][name])
        plan = right[name if name in ("late","nominal") else name+"_issue"]
        common = None if name=="late" else (native["late"],errors["late"])
        errors[name],rgb = audit.replay_method(private,meta["draw"],issued,slots,prefix["prefix"],plan,
                                               result,pool,common)
        check(digest(rgb)==after["rgb"], "Replan without actual issued camera")
        native[name] = result
    # Historical Direct is scored only from its own verified original trajectories.
    direct = fit.retrieve(location/"frozen.npz",old["arms"]["frozen"])
    check(np.all(direct["success"] | (direct["stops"]==50)), "Direct stopping drift")
    native["direct"] = direct
    late = native["late"]
    colors = np.array(read(run.base.motion.rgb.OUT/"design.json")["colors"])
    jobs = [(*private[j],meta["draw"]+int(j),late["sent"][j,:late["stops"][j]],late["success"][j],
             late["final"][j],colors) for j in slots]
    cameras = list(pool.map(audit.render,jobs,chunksize=2))
    check(all(set(c)=={str(t) for t in (30,40,50) if t<=late["stops"][j]}
              for c,j in zip(cameras,slots,strict=True)),"Missing measured camera")
    observed = audit.evidence(initial["cls_late"],prefix["cls_late"],left,right,slots,cameras)
    records = [dict(weight=meta["weight"],draw=meta["draw"],slot=i,source=e,start=t,arms={})
               for i,(e,t) in enumerate(starts)]
    for i,v in zip(slots,observed,strict=True):
        records[i]["observation"] = v
    for name,result in native.items():
        first,peak,_ = play.difference(result,native["feedback"])
        if name!="direct":
            check(np.all((first==0)|(first>25)),"Intervention before the observation")
        for i,r in enumerate(records):
            stop = int(result["stops"][i])
            v = dict(success=int(result["success"][i]),stop=stop,first=int(first[i]),peak=float(peak[i]),
                     issued=digest(result["sent"][i,:stop]))
            if name!="direct":
                v["terminal"] = errors[name][i].tolist()
            r["arms"][name] = v
    print("Rebuilt response repeat",key,flush=True)
    return records, dict(limit=limit,checks=checks)


def repeat(published: dict, other: dict) -> bool:
    """Require both full panels, all supplementary weights and both halves to improve."""
    return bool(published["net"]>0 and other["net"]>0 and min(other["halves"])>0
                and min(other["effects"]["net"])>0 and other["effects"]["interval"][0]>0)


def contrasts(y: dict, sources: np.ndarray) -> dict:
    check(len(run.FAMILY)==len(set(run.FAMILY))==14 and set(y)=={"direct",*fb.ARMS},
          "Incorrect comparison family")
    return {m+"-"+k:stats.comparison(y[m],y[k],sources,100) for m,k in run.FAMILY}


def summarize(group: str, rows: list) -> dict:
    spec,_ = run.parent.old.audited(group)
    ordered = sorted(rows,key=lambda r:(r["weight"],r["draw"],r["slot"]))
    coords = [(r["weight"],r["draw"],r["slot"],r["source"],r["start"]) for r in ordered]
    check(coords==[(w,d,j,e,t) for w in TRAIN for d in sorted(spec["draws"])
                   for j,(e,t) in enumerate(spec["inputs"][str(d)]["starts"])], "Crossed origin")
    n = len(rows)//3
    ids = np.asarray([r["source"] for r in ordered[:n]])
    enter = np.asarray(["observation" in r for r in ordered])
    check((len(set(ids)),int((~enter).sum()))==BASELINES[group][:2], "Changed exposure")
    counts, y = {},{}
    for k in ("direct",*fb.ARMS):
        arm = [r["arms"][k] for r in ordered]
        wins = np.array([v["success"] for v in arm])
        stops = np.array([v["stop"] for v in arm])
        check(np.isin(wins,(0,1)).all() and np.all((stops>=1)&(stops<=50)) and np.all((wins==1)|(stops==50))
              and (k=="direct" or np.array_equal(stops>25,enter))
              and all((v["first"]>0)==(v["issued"]!=r["arms"]["feedback"]["issued"])
                      for v,r in zip(arm,ordered,strict=True)), "Changed stop or action comparison")
        y[k] = wins.reshape(3,n)
        counts[k] = dict(success=int(wins.sum()), first=int((stops<=25).sum()),
                         by_weight=y[k].sum(1).tolist(), changed=sum(v["first"]>0 for v in arm),
                         above=sum(v["peak"]>1.e-4 for v in arm))
    check(tuple(counts[k]["success"] for k in ("nominal","late","direct"))==BASELINES[group][2:],
          "Historical baseline changed")
    records = [r["observation"] for r in ordered if "observation" in r]
    diagnostics = {}
    for k in fb.METHODS:
        items = [r["methods"][k] for r in records]
        initial = [v["first"] for v in items if v["first"] is not None]
        future = {}
        for t in ("30","40","50"):
            x = [v["later"][t] for v in items if t in v["later"]]
            future[t] = dict(covered=len(x), present=sum(t in r["measured"] for r in records),
                             mse=float(np.mean(x)) if x else None)
        diagnostics[k] = dict(t25_rows=len(initial), t25=float(np.mean(initial)), future=future)
    return dict(total=len(rows), origins=len(set(ids)), exposed=int(enter.sum()), counts=counts,
                paired=contrasts(y,ids), predictions=diagnostics)


def decision(panels: dict) -> dict:
    check(set(panels)==set(run.GROUPS), "Missing panel")
    one,two = [panels[k]["paired"] for k in run.GROUPS]
    passed = {k:repeat(v,two[k]) for k,v in one.items()}
    pvals = {g+"/"+k:x["signs"]["p"] for g,p in panels.items() for k,x in p["paired"].items()}
    check(len(pvals)==28,"Incomplete Holm family")
    return dict(repeated=passed,holm=stats.paired.holm(pvals))


def verify(args) -> None:
    folder,cache = run.roots(args.pilot)
    spec = run.design(args.pilot)
    file = folder/"receipts.json"
    book = read(file)
    check(spec==read(folder/"design.json") and sha(folder/"design.json")==book["design"]
          and (args.pilot or read(file.with_suffix(".verified.json"))==dict(record=sha(file))),
          "Unverified prospective actions")
    rows = run.visit(args,spec,False,lambda *x:cell(*x,folder,cache,book))
    check(set(rows)==set(book["cells"]) and book==read(file), "Unverified comparison")
    if not args.pilot:
        records = {g:[r for k,(items,_) in rows.items() if spec["batches"][k]["group"]==g
                      for r in items] for g in run.GROUPS}
        panels = {g:summarize(g,x) for g,x in records.items()}
        out = dict(receipt=sha(file),records=records,panels=panels,**decision(panels),
                   audit={k:x for k,(_,x) in rows.items()})
        dev.seal(folder/"outcomes.json",out,args.verify)
    print("Verified response repeat audit",len(rows),len(fb.ARMS),flush=True)


if __name__=="__main__":
    verify(dev.options())
