"""Audit blindness, recurrence and source-paired content scores before revealing results."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_erasure_window as window_audit
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_erasure_forecast as run
from mqr.jepa import erasure_inference as infer
from mqr.jepa import erasure_memory as mem


def manual(model: infer.Observers, past: mem.Prefix, name: str, gain: torch.Tensor) -> torch.Tensor:
    """Reconstruct the last-visible reset directly without reading a saved memory."""
    z,u = past
    if name == "blank":
        return model.empty.expand(len(z), -1)
    if name == "last":
        return z[:, 1]
    if name in infer.PUBLIC:
        net = model.window if name.startswith("window_") else model.frozen
        return window_audit.independent(net, past, name.endswith("_roll"))
    key = name if name in mem.ARMS else ("integral" if name=="online_integral" else "ring")
    obs = model.networks[key]
    last = z[:,1].contiguous()
    if name=="mismatch":
        last = torch.cat((last[-1:],last[:-1]),0)
    q = model.chart(last)
    x = obs.lift(q)
    v = (u[:,1:]*model.stats[1]+model.stats[0]).clamp(-1,1)
    if name=="sum":
        return obs.decoder(obs.lift(q+(v.double().flatten(1,2).sum(1)/20.).float()))
    if name!="halt":
        steps = range(v.size(1))
        for j in reversed(steps) if name=="reverse" else steps:
            command = v[:,j]
            if name in ("online", "online_integral"):
                command = command * gain[:,None]
            if name=="layer_swap":
                correction = obs.transport(torch.cat([x,command.reshape(len(x),10)],1)).tanh()
                angle = mem.angles(command.sum(1)/20. + .25*correction[:,:2],obs.frequency)
                x = mem.turn(x,.1*correction[:,66:],shifted=True)
                x = mem.turn(x,angle+.1*correction[:,2:66])
            else:
                x = obs.advance(x,command,coupled=name!="uncoupled")
    return obs.decoder(x)


def verify_provenance(model: infer.Observers, arrays: dict, z: torch.Tensor,
                      u: torch.Tensor, span: int, evidence: dict) -> None:
    """Use explicit, owned copies. Deliberately poison every hidden state and future control."""
    n, first = len(z), 55-5*(span+1)
    obs = torch.cat([z[:,first:first+1],z[:,first+5:first+6],model.empty.repeat(n,span,1)],1)
    control = torch.stack([u[:,i:i+5] for i in range(first,55,5)],1)
    past = mem.Prefix(obs,control)
    check([digest(x.cpu().numpy()) for x in past]==evidence["inputs"], "History misaligned")
    altered = z.new_full(z.shape, torch.nan)
    altered[:,first] = z[:,first]
    altered[:,first+5] = z[:,first+5]
    mask = torch.full_like(u,torch.nan)
    mask[:,first:55]=u[:,first:55]
    safe = mem.planner_view(altered,mask,model.empty,span)
    check(all(torch.equal(a,b) for a,b in zip(past,safe.past,strict=True)), "A hidden frame leaked")
    check(set(arrays)==set(infer.NAMES)|{"gain"}, "Missing submitted forecasts")
    q = model.chart(obs[:,:2].contiguous())
    w = (control[:,0]*model.stats[1]+model.stats[0]).clamp(-1.,1.).sum(1)/20.
    dv = q[:,1]-q[:,0]
    gain = (((dv*w).sum(1,keepdim=True)+1./64.)/((w*w).sum(1,keepdim=True)+1./64.)).clamp(.75,1.25)
    check(np.array_equal(arrays["gain"],gain.cpu().numpy()), "Different calibration")
    # Perturb the whole batch except the first row; computation layout stays fixed.
    repacked = mem.Prefix(torch.cat((obs[:1],obs[1:].flip(0)),0),
                          torch.cat((control[:1],control[1:].flip(0)),0))
    for name in infer.NAMES:
        y = manual(model,past,name,gain)
        check(y.shape==(n,192) and np.array_equal(y.cpu().numpy(),arrays[name]), "Forecast mismatch "+name)
        if name!="mismatch":
            check(torch.equal(y[:1],model(name,repacked)[:1]), "Batch interaction "+name)


def dispersion(z: np.ndarray) -> tuple[float,float]:
    """Trace of the sample covariance per coordinate and entropy rank of its eigenvalues."""
    x = z.astype(np.float64)
    if np.all(x==x[:1]):
        return 0.,0.
    x -= x.mean(0)
    values = np.linalg.svd(x,compute_uv=False)**2
    prob = values[values>0]/values.sum()
    return float(values.sum()/((len(x)-1)*x.shape[1])), float(np.exp(-prob@np.log(prob)))


def metrics(z: np.ndarray, target: np.ndarray) -> tuple[dict,np.ndarray]:
    """Each row participates once as query and once as the same-decision candidate."""
    check(z.shape==target.shape and z.ndim==2 and len(z)>1 and np.isfinite(z).all(), "Bad queries")
    x,y = z.astype(float),target.astype(float)
    dist = np.stack([np.square(y-a).mean(1) for a in x])
    idx = dist==dist.min(1,keepdims=True)
    hit = idx.diagonal().astype(float) / idx.sum(1)
    mse = dist.diagonal()
    v, rank = dispersion(x)
    base, _ = dispersion(y)
    check(base>0 and np.isfinite(dist).all() and np.allclose(mse,((x-y)**2).mean(1)),
          "Degenerate decision set or mismatched labels")
    return dict(mse=float(mse.mean()),retrieval=float(hit.mean()),ratio=v/base,rank=rank), np.stack((mse,hit),1)


def paired(table: dict, seeds: list, n: int) -> tuple:
    resample = np.random.default_rng(861541).integers(0,n,(10000,n))
    panels = {}
    for span in run.data.SPANS:
        cases = [table[f"s{seed}-l{span}"] for seed in seeds]
        means = {key:{metric:float(np.mean([c["scores"][key][metric] for c in cases]))
                      for metric in ("mse","retrieval","ratio","rank")} for key in infer.NAMES}
        intervals = {}
        for left,right in [("ring",k) for k in infer.NAMES if k!="ring"]+[
                ("online","ring"),("online_integral","integral")]:
            diff = np.array([np.array(c["per_source"][left])-c["per_source"][right] for c in cases])
            d = diff.mean(0)
            draws = d[resample].mean(1)
            intervals[left+"-"+right] = dict(mean=d.mean(0).tolist(),weights=diff.mean(1).tolist(),
                                               ci=np.quantile(draws,[.025,.975],axis=0).T.tolist())
        panels[str(span)] = dict(scores=means,contrasts=intervals)
    effect = panels["10"]["contrasts"]["ring-frozen_roll"]["mean"]
    return panels, bool(effect[0]<0 and effect[1]>0)


@torch.inference_mode()
def main() -> None:
    args = run.options()
    gpu = run.data.setup()
    cfg = run.manifest(args.pilot,gpu)
    folder,cache = run.folders(args.pilot)
    item = signed(folder/"submitted.json")
    check(cfg==read(folder/"design.json") and item["design"]==sha(folder/"design.json")
          and len(item["items"])==len(cfg["models"])*len(cfg["spans"]), "Missing decision batch")
    spec,a = run.fit.source(cfg["split"],gpu)
    z,u,blank,stats = run.inputs(a,spec)
    truth = a["z"][55::81]
    table = {}
    for seed in cfg["models"]:
        model = run.observers(int(seed), args.pilot, stats, blank)
        for span in cfg["spans"]:
            name = f"s{seed}-l{span}"
            status = item["items"][name]
            arr = run.fit.archive.retrieve(cache/(name+".npz"),status["arrays"])
            verify_provenance(model,arr,z,u,span,status)
            scores,raw = {},{}
            for k in infer.NAMES:
                scores[k],values = metrics(arr[k],truth)
                raw[k] = values.tolist()
            table[name] = dict(scores=scores,per_source=raw,gains=arr["gain"].ravel().tolist())
        del model
        torch.cuda.empty_cache()
    panels, advance = paired(table,list(cfg["models"]),len(z))
    check(cfg==run.manifest(args.pilot,gpu), "Forecast changed")
    run.fit.seal(folder/"audit.json",dict(submission=sha(folder/"submitted.json"), target=digest(truth),
                 truth=dispersion(truth)[1], rows=len(truth), details=table, panels=panels,
                 advance=advance and not args.pilot),args.verify)
    print("Audited erased-state predictions",len(table),len(truth),flush=True)


if __name__=="__main__":
    main()
