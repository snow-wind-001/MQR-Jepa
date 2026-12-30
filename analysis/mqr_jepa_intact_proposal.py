"""Independently verify development Givens regression and the upstream CEM draws.

The controller uses sufficient statistics. This checker re-fits on the
available rows by QR least-squares with explicit ridge rows, rotates with
sine and cosine, and independently replays GPU random draws in slot order.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, executed, read, source_facts
from analysis.mqr_jepa_intact_guarded import inverse_transform, pool_check, validate
from analysis.mqr_jepa_intact_recovery import initial_states, simulate
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_proposal as trial


def rotations(z: np.ndarray, width: float, mode: str) -> np.ndarray:
    d = np.diff(z,axis=1,prepend=np.zeros_like(z[:,:1]))
    result = np.zeros_like(d[:,0])
    last = np.ones(len(z))
    for j in ((0,2,1,3,4) if mode=="swap" else range(5)):
        norms = np.linalg.norm(d[:,j],axis=1)
        units = d[:,j]/np.where(norms>0,norms,1.)[:,None]
        angle = np.arctan2(norms,width)
        s,c = np.sin(angle),np.cos(angle)
        if mode=="sum":
            result += s[:,None]*units
        else:
            dot = (result*units).sum(1)
            result += ((c-1)*dot+s*last)[:,None]*units
            last = c*last-s*dot
    if mode!="sum":
        check(np.allclose(np.square(result).sum(1)+last*last,1.,atol=1e-12,rtol=0),"Unit norm lost")
    return result


def ridge(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve augmented least squares without forming normal equations."""
    n = a.shape[1]
    scale = np.linalg.norm(a)*np.sqrt(.05/n)
    return np.linalg.lstsq(np.vstack([a,scale*np.eye(n)]),
                           np.concatenate([b,np.zeros((n,*b.shape[1:]))]),rcond=None)[0]


def estimate(a: np.ndarray, z: np.ndarray, g: np.ndarray, mode: str) -> tuple:
    """Re-fit from 128 or 256 candidates, using the initial scale on both rounds."""
    if mode=="neutral":
        return 0.,0.,None
    x = (a.astype(float)-a[0]).reshape(len(a),5,5,-1).mean(2).reshape(len(a),-1)
    dz = z[:,1:].astype(float)-z[0,1:]
    d = np.diff(dz[:128],axis=1,prepend=np.zeros_like(dz[:128,:1]))
    scale = np.linalg.norm(d)/np.sqrt(128*5)
    goal = g.astype(float)-z[0,-1]
    y = dz[:,-1]
    if (scale<1e-8 or np.linalg.norm(goal)<1e-8 or
            min(np.linalg.norm(k[-128:]) for k in (x,y))<1e-8*np.sqrt(128)):
        return scale,0.,None
    if mode=="coherent":
        return scale,0.,np.zeros((5,2))
    factor = 0.
    if mode!="endpoint":
        target = np.linspace(goal/5.,goal,5)
        features = rotations(np.vstack([dz,target[None]]),scale,mode)
        factor = np.linalg.norm(y[:128])/max(np.linalg.norm(features[:128]),1e-8*np.sqrt(128))
        y = np.hstack([y,features[:-1]*factor])
        goal = np.r_[goal,features[-1]*factor]
    if mode=="recent":
        x,y = x[-128:],y[-128:]
    mx,my = x.mean(0),y.mean(0)
    jac = ridge(x-mx,y-my)
    result = ridge(jac.T,goal-my+mx@jac)
    result *= min(1.,.75*np.sqrt(10.)/max(np.linalg.norm(result),1e-12))
    return scale,factor,result.reshape(5,2)


def update_candidates(a: np.ndarray, z: np.ndarray, g: np.ndarray, mode: str, raw: np.ndarray,
                      mean: np.ndarray, snapshot: dict) -> tuple[float,np.ndarray]:
    scale,factor,offset = estimate(a,z,g,mode)
    rows = 0 if mode in ("coherent","neutral") or offset is None else (128 if mode=="recent" else len(a))
    check(snapshot["updates"]*128==len(a) and snapshot["regression_rows"]==rows and
          np.allclose([scale,factor],[snapshot["scale"],snapshot["ratio"]],rtol=1e-10,atol=1e-11),
          "Regression scale or count changed")
    updated = raw.copy()
    if offset is None:
        check(snapshot["offset"] is None, "Unregistered update")
        return 0.,updated
    true = np.asarray(snapshot["offset"])
    check(np.allclose(true,offset,rtol=1e-9,atol=1e-10) and np.sqrt(np.mean(true*true))<=.75+1e-12,
          "Regression correction mismatch")
    for j in range(65,128):
        level = .5*(1+(j-65)//21)
        noise = ((raw[j].astype(float)-mean).reshape(5,5,2).sum(1)/np.sqrt(5.))
        if (j-65)%21==0:
            noise.fill(0.)
        delta = (noise+level*true)[:,None,:]
        updated[j] = (a[0].reshape(5,5,2) + delta).reshape(5,10)
    return float(np.max(abs(true-offset))),updated


def winner_label(k: int) -> str:
    if k==384:
        return "final_mean"
    if k==0:
        return "direct"
    if k<128:
        return "initial_draw"
    return "revised_range" if k%128>=65 else "retained_range"


def replay_slot(handle, key: str, decision: dict, log: dict, mode: str, gen, stats: np.ndarray) -> tuple:
    names = ("actions","paths","goal","costs","raw")
    arrays = {f"{decision['slot']}_{x}":handle[key+"_"+x] for x in names}
    a,z,c,g = pool_check(arrays,decision["slot"],decision)
    raw = arrays[f"{decision['slot']}_raw"]
    hashes = {key+"_"+x:digest(arrays[f"{decision['slot']}_{x}"]) for x in names}
    check(log["slot"]==decision["slot"] and log["mode"]==mode and raw.shape==a.shape
          and log["first_round"] == {k:digest(v[:128]) for k,v in
                                    (("raw",raw),("paths",z),("costs",c))}
          and np.array_equal(raw[:128],a[:128]) and np.array_equal(z[0],z[128])
          and np.array_equal(z[0],z[256]) and len(log["rounds"])==3,"Initial batch or reference path changed")
    ref = torch.tensor(a[0:1],device="cuda")
    best = mean = ref.clone()
    std = torch.full_like(mean,.25)
    err = 0.
    for r in range(3):
        j = r*128
        noise = torch.randn((1,128,5,10),generator=gen,dtype=torch.float32,device="cuda")
        orig = noise*std[:,None]+mean[:,None]
        orig[:,0],orig[:,1] = ref,best
        check(np.array_equal(orig[0].cpu().numpy(),raw[j:j+128]),"Different raw noise, mean or standard deviation")
        if r:
            error,recovered = update_candidates(a[:j],z[:j],g,mode,raw[j:j+128],
                                                mean[0].cpu().numpy(),log["rounds"][r-1])
            err = max(err,error)
            check(np.array_equal(recovered[:65],a[j:j+65]) and
                  np.allclose(recovered,a[j:j+128],atol=1e-7,rtol=2e-7),
                  "Incorrect replacement or altered original samples")
        scores = torch.tensor(c[j:j+128][None],device="cuda")
        elite = torch.topk(scores,k=16,dim=1,largest=False).indices
        elites = torch.tensor(a[j:j+128][None],device="cuda")[torch.arange(1,device="cuda")[:,None],elite]
        mean = elites.mean(dim=1)
        std = elites.std(dim=1,unbiased=False).clamp(min=.0001,max=10.)
        best = torch.tensor(a[np.argmin(c[:j+128])][None],device="cuda")
        check(log["rounds"][r]["elite"]==elite[0].tolist()
              and digest(mean[0].cpu().numpy())==log["rounds"][r]["mean"],"Incorrect elite update")
    check(np.array_equal(raw[-1],a[-1]) and np.array_equal(a[-1],mean[0].cpu().numpy())
          and log["changed"]==int(np.any(raw!=a,axis=(1,2)).sum()),"Wrong final mean or count")
    k = decision["winner"]
    commands = inverse_transform(a,stats)
    receipt = {"changed":log["changed"], "unique":len(set(u.tobytes() for u in commands)),
               "winner":k, "winner_type":winner_label(k), "max_inverse_error":err,
               "max_bytes":max(u["regression_bytes"] for u in log["rounds"][:2]),
               "first_best_cost":float(c[:128].min()), "winner_cost":float(c[k])}
    return commands[k],receipt,hashes


def evaluate(root: Path, home: Path, panel: str, path: Path, facts: dict, gpu: str) -> dict:
    row = read(path)
    basefile = root/f"guarded-pusht-{panel}"/(trial.guarded.key("pusht",row["train_seed"],
                                                                row["eval_seed"],"baseline")+".json")
    neutral = read(path.with_name(trial.guarded.key("pusht",row["train_seed"],row["eval_seed"],"late_neutral")+".json"))
    base = read(basefile)
    ext = row["extension"]
    check(ext["scope"]=="development_custom_search_distribution" and row["physical_gpu_uuid"]==gpu
          and ext["reference_sha256"]==e1.sha256_file(basefile) and ext["sources"]==trial.sources()
          and path.stem==trial.guarded.key("pusht",row["train_seed"],row["eval_seed"],row["mode"]),
          "Wrong run or reference")
    validate(row,facts[row["eval_seed"]],home)
    trial.compare(base,row)
    trial.first_round_check(row,neutral)
    stage,arm = row["mode"].split("_")
    check(row["mode"]==trial.label(stage,arm), "Mismatched intervention")
    t = row["trace"]
    sent = executed(row)
    original = executed(base)
    stats = np.asarray(t["primitive_mean_scale"])
    check(digest(stats)==t["action_statistics_sha256"] and len(ext["diagnostics"])==len(row["selection"]),
          "Wrong action units or decisions")
    gen = torch.Generator(device="cuda").manual_seed(row["eval_seed"])
    summaries,hashes = [],{}
    with np.load(home/row["cache"],allow_pickle=False) as handle:
        for q,sel in enumerate(row["selection"]):
            desc = ext["diagnostics"][q]
            check(len(desc)==len(sel["slots"]), "Unexpected readout count")
            batch = {}
            mode = arm if q>0 or stage=="both" else "neutral"
            for j,i in enumerate(sel["slots"]):
                actions,report,stamps = replay_slot(handle,f"{q}_{i}",sel["decisions"][j],desc[j],mode,gen,stats)
                n = min(25,t["live_steps"][i]-25*q)
                check(n>0 and actions[:n].tobytes()==sent[q*25:q*25+n,i].tobytes(),"Wrong deployed command")
                batch[str(i)] = report
                hashes.update(stamps)
            summaries.append(batch)
        check(hashes==row["array_digests"] and set(hashes)==set(handle), "Changed candidate cache")
    a = base["trace"]["live_steps"]
    b = t["live_steps"]
    before = [i for i,x in enumerate(a) if x>25]
    after = [i for i,x in enumerate(b) if x>25]
    common = set(before)&set(after)
    changed_first,changed_sent,changed_later = [],[],[]
    result = row["episode_successes"]
    check(all(j in (0,1) for j in result),"Bad outcome encoding")
    for i,initial in enumerate(initial_states(row,home)):
        stop = min(a[i],b[i])
        diff = np.any(original[:stop,i]!=sent[:stop,i],axis=1)
        if diff.any():
            changed_sent.append(i)
        else:
            check(a[i]==b[i] and result[i]==base["episode_successes"][i],"Outcome changed without action")
        if diff[:25].any():
            changed_first.append(i)
        if diff[25:].any():
            changed_later.append(i)
        padded = np.full((50,2),np.nan,dtype=np.float32)
        padded[:len(sent)] = sent[:,i]
        check(simulate(initial,row["eval_seed"]+i,padded[:25],padded[25:])==(bool(result[i]),b[i]),
              "Failed physical outcome replay")
    rescues = [i for i,r in enumerate(result) if r and not base["episode_successes"][i]]
    harms = [i for i,r in enumerate(result) if not r and base["episode_successes"][i]]
    slots = [slot for batch in summaries for slot in batch.values()]
    print(path.stem,base["successes"],sum(result),len(before),len(after),rescues,harms,flush=True)
    return dict(n=row["n_eval"],base=base["successes"],successes=sum(result),rescued=rescues,harmed=harms,
                replanned_base=before,replanned=after,changed_sent=changed_sent,changed_first=changed_first,
                changed_later=changed_later,common_survivors=len(common),
                shifted_survivors=sorted(i for i in common if before.index(i)!=after.index(i)),
                search_calls=len(slots),scored_total=len(slots)*385,scored_base=(len(result)+len(before))*385,
                unique_commands=sum(c["unique"] for c in slots),changed_proposals=sum(c["changed"] for c in slots),
                winner_types=dict(Counter(c["winner_type"] for c in slots)),
                max_statistics_bytes=max(c["max_bytes"] for c in slots),
                max_inverse_error=max(c["max_inverse_error"] for c in slots),slots=summaries,
                record=e1.sha256_file(path),reference=ext["reference_sha256"])


def report(root: Path, home: Path, panel: str, gpu: str) -> dict:
    """Require all predefined weights and controls for the requested development batch."""
    n,weights,draws = trial.PANELS[panel]
    modes = ("neutral","ring") if panel=="smoke" else trial.MODES
    keys = [trial.guarded.key("pusht",w,d,trial.label(s,m))
            for w in weights for d in draws for s in trial.STAGES for m in modes]
    folder = root/f"proposal-pusht-{panel}"
    check(set(keys)=={p.stem for p in folder.glob("dev-pusht-*.json")}, "Incomplete or expanded panel")
    facts = source_facts(home,"pusht","dev",n,draws)
    seen = set()
    for tag in ("dev1","check3"):
        if panel not in ("check3","check4") or tag==panel:
            break
        old = root/f"guarded-pusht-{tag}"
        for f in old.glob("*baseline.json"):
            seen.update(k for k,t in read(f)["starts"])
    selection = {}
    for d in draws:
        starts = facts[d]["starts"]
        selection[d] = [i for i,(ep,t) in enumerate(starts) if ep not in seen]
        seen.update(ep for ep,t in starts)
    results,counters = {},{"full":{},"new_source":{}}
    for key in keys:
        path = folder/(key+".json")
        r = read(path)
        item = evaluate(root,home,panel,path,facts,gpu)
        results[key] = item
        for group,ids in (("full",list(range(n))),("new_source",selection[r["eval_seed"]])):
            entry = counters[group].setdefault(r["mode"],Counter())
            hits = sum(r["episode_successes"][i] for i in ids)
            count = lambda k:sum(i in ids for i in item[k])
            saved,lost = count("rescued"),count("harmed")
            before,after = count("replanned_base"),count("replanned")
            entry.update(n=len(ids),base=hits-saved+lost,successes=hits,rescued=saved,harmed=lost,
                         changed_sent=count("changed_sent"),changed_first=count("changed_first"),
                         changed_later=count("changed_later"),resumed=after,resumed_base=before,
                         shifted=count("shifted_survivors"),scored_total=(len(ids)+after)*385,
                         scored_base=(len(ids)+before)*385)
    return {"scope":"development_search_only", "cells":results,"summary":counters,
            "new_slots":{str(k):v for k,v in selection.items()},
            "source":{p.name:e1.sha256_file(p) for p in [Path(__file__),ROOT/"analysis/mqr_jepa_intact_guarded.py",
                                                           ROOT/"analysis/mqr_jepa_intact_recovery.py"]}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--home",type=Path,default=e1.DEFAULT_HOME)
    p.add_argument("--panel",choices=trial.PANELS,required=True)
    p.add_argument("--verify",action="store_true")
    a = p.parse_args()
    gpu = e1.bind_gpu()
    output = a.root/f"proposal-pusht-{a.panel}"/"proposal_replay.json"
    result = report(a.root,a.home,a.panel,gpu)
    if output.exists() or a.verify:
        check(read(output)==result,"Search replay changed")
    else:
        e1.write_json(output,result)


if __name__ == "__main__":
    main()
