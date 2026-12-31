"""Recover every fixed residual, interpolation and decision-time score independently."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_erasure_forecast as old
from analysis import mqr_jepa_window_residual as review
from analysis import mqr_jepa_window_cache as teacher
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_window_dev as run

mem, wm = run.mem,run.wm


def fitcheck(seed: int, trial: int, gpu: str, obs) -> tuple:
    """Match the single shared coefficient using explicit observer prefixes on training only."""
    folder, path = run.source.paths(trial)
    config, x, rows = run.source.table(trial,gpu)
    seg = rows[:config["train"]]
    idx = np.flatnonzero(np.r_[True, seg[1:,0]!=seg[:-1,0]])
    check(len(set(seg[idx,0]))==len(idx) and not set(seg[idx,0]).intersection(rows[len(seg):,0]),
          "Repeated support or leaking labels")
    file = signed(folder/f"{seed}.json")
    base = run.archive.retrieve(path/f"{seed}.npz",file["arrays"])["prior"][idx,1:].astype(float)
    starts = seg[idx,1]
    truth = x["z"][starts[:,None]+np.arange(10,56,5)]
    anchors = torch.from_numpy(x["z"][starts[:,None]+[0,5]]).cuda()
    blocks = torch.from_numpy(x["actions"][starts[:,None]+np.arange(55)]).cuda().reshape(len(idx),11,5,2)
    out = {}
    for name in ("ring","gru"):
        before = []
        for t in range(1,11):
            prefix = mem.Prefix(torch.cat((anchors,obs.empty.expand(len(idx),t,-1)),1),blocks[:,:t+1])
            before.append(obs(name,prefix).cpu().numpy())
        diff = np.stack(before,axis=1)-base
        q = np.vdot(diff,truth-base)/max(np.vdot(diff,diff),1.e-24)
        out[name] = float(np.clip(q,0.,1.))
    return out, digest(seg[idx])


def rebuild(net, z, u, span, evidence, given, obs, legacy) -> float:
    start = 50-5*span
    anchors = torch.stack((z[:,start],z[:,start+5]),1)
    actions = torch.stack([u[:,k:k+5] for k in range(start,55,5)],1)
    packed = mem.Prefix(torch.cat((anchors, obs.empty.expand(len(u),span,-1)),1),actions)
    check(evidence["inputs"]==[digest(t.cpu().numpy()) for t in packed], "Observation scope changed")
    # Forbid any possible source of hidden states or as-yet unexecuted controls.
    fake = torch.full_like(z,torch.nan)
    spoof = torch.full_like(u,torch.nan)
    fake[:,start:start+6:5] = anchors
    spoof[:,start:55] = u[:,start:55]
    clean = mem.planner_view(fake,spoof,obs.empty,span).past
    tr = run.trajectory(obs.window,clean)
    rebuilt = teacher.explicit(obs.window,anchors,actions.flatten(2))
    check(torch.equal(rebuilt,tr.priors) and np.array_equal(given["blind"],rebuilt[:,0].cpu().numpy())
          and np.array_equal(given["base"],legacy["window_roll"])
          and set(given)==set(run.MODES)|{"blind"}, "Incorrect forecast")
    maximum = 0.
    for k in run.train.MODES:
        model = net[k] if k in wm.ARMS else net["ring"]
        expected = review.rebuild(model,tr,"full" if k in wm.ARMS else k)[:,-1].cpu().numpy()
        maximum = max(maximum,float(abs(expected-given[k]).max()))
        check(np.allclose(given[k],expected,rtol=2.e-5,atol=1.e-5),"Residual mismatch "+k)
    check(np.array_equal(given["frozen_roll"],legacy["frozen_roll"]), "Wrong release")
    for k in ("ring","gru"):
        w = evidence["weights"][k]
        mix = (1.-w)*given["base"].astype(float)+w*legacy[k].astype(float)
        check(np.array_equal(given["old_"+k],legacy[k]) and
              abs(mix-given["mix_"+k]).max()<1.e-6, "Changed constant baseline")
    return maximum


def paired(rows: dict, seeds: list, n: int) -> dict:
    draws = np.random.default_rng(275419).integers(0,n,(10000,n))
    panels = {}
    for L in (2,6,10):
        group = [rows[f"s{seed}-l{L}"] for seed in seeds]
        means = {k:{h:float(np.mean([r["scores"][k][h] for r in group]))
                    for h in ("mse","retrieval","rank","ratio")} for k in run.MODES}
        intervals = {}
        for k in run.MODES:
            if k=="ring":
                continue
            diff = np.array([np.array(r["per_source"]["ring"])-r["per_source"][k] for r in group])
            delta = diff.mean(0)
            boot = delta[draws].mean(1)
            intervals[k] = dict(seed_diff=diff.mean(1).tolist(),delta=delta.mean(0).tolist(),
                                interval=np.quantile(boot,[.025,.975],axis=0).T.tolist())
        panels[str(L)] = dict(scores=means,contrasts=intervals)
    return panels


@torch.inference_mode()
def main() -> None:
    args, gpu = run.prior.options(), run.source.data.setup()
    cfg, previous, history = run.dependencies(args.pilot,gpu)
    trial = int(bool(args.pilot))
    folder, cache = run.paths(args.pilot)
    record = signed(folder/"submitted.json")
    check(read(folder/"design.json")==cfg and record["design"]==sha(folder/"design.json")
          and len(record["items"])==3*len(cfg["seeds"]), "Changed developmental test")
    spec, x = run.fit.source(cfg["split"],gpu)
    z,u,blank,stats = run.prior.inputs(x,spec)
    truth = z[:,55].cpu().numpy()
    check(signed(run.prior.folders(trial)[0]/"audit.json")["target"]==digest(truth),
          "Mismatched hidden evaluation time")
    results = {}
    for seed in cfg["seeds"]:
        obs = run.prior.observers(seed,trial,stats,blank)
        weights, fit_ids = fitcheck(seed,trial,gpu,obs)
        models = {k:run.train.restore(seed,trial,k) for k in wm.ARMS}
        for span in (2,6,10):
            key = f"s{seed}-l{span}"
            item = record["items"][key]
            check(max(abs(v-item["weights"][k]) for k,v in weights.items())<1.e-9
                  and fit_ids==item["sources"], "Incorrect fit")
            arrays = run.archive.retrieve(cache/(key+".npz"),item["arrays"])
            source = run.archive.retrieve(previous/(key+".npz"), history["items"][key]["arrays"])
            gap = rebuild(models,z,u,span,item,arrays,obs,source)
            scores, values = {}, {}
            for k in run.MODES:
                scores[k], rows = old.metrics(arrays[k], truth)
                values[k] = rows.tolist()
            results[key] = dict(peak=gap,scores=scores,per_source=values,weights=item["weights"])
        del models, obs
        torch.cuda.empty_cache()
    panels = paired(results,cfg["seeds"],len(z))
    summary = {k:{"10":v} for k,v in panels["10"]["scores"].items()}
    passed = run.gate(dict(scores=summary)) and not args.pilot
    run.seal(folder/"audit.json",dict(submission=sha(folder/"submitted.json"), target=digest(truth),
             rows=len(z), advance=passed, panels=panels, details=results),args.verify)
    print("Reconstructed frozen residual models",len(z),len(results))


if __name__ == "__main__":
    main()
