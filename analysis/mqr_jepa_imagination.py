"""Independently rederive fitted reciprocal LeWM gates and all held predictions."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check,digest,read
from analysis.mqr_jepa_temporal_counts import sha,signed
from experiments import mqr_jepa_imagination as run
from mqr.jepa import imagination as core


def estimate(x: torch.Tensor, y: torch.Tensor) -> float:
    """Independent normal equation with a nonnegative upper and lower bound."""
    v=x.cpu().numpy().astype(float).ravel()
    w=y.cpu().numpy().astype(float).ravel()
    norm=v@v
    return float(np.clip((v@w)/norm,0.,1.)) if norm else 0.


def replay(model: core.Coupled, start: core.Start, u: torch.Tensor, gains: torch.Tensor,
           labels: torch.Tensor|None=None) -> tuple:
    """Advance explicit LeWM token buffers, verifying each rotation and scalar."""
    z,h=start
    history=[z]
    states=[]
    stats=model.stats
    a=model.world.action_encoder(u)
    max_error=0.
    for i in range(5):
        source=torch.stack(history[-3:],1)
        x=model.world.predictor(source,a[:,max(0,i-2):i+1])
        pred=model.world.pred_proj(x.flatten(0,1)).reshape_as(source)[:,-1]
        raw=(u[:,i].view(len(z),5,2)*stats[1]+stats[0]).clamp(-1.,1.)
        if model.mode=="jepa":
            next_z=pred
        elif model.mode=="ring_only":
            h=model.net.advance(h,raw)
            next_z=model.net.decoder(h)
        else:
            prior=model.net.advance(h,raw)
            pos=model.chart(model.net.decoder(prior))
            d=(model.chart(pred)-pos).clamp(-.125,.125)
            if labels is not None:
                expected=0. if model.mode=="one_way" else estimate(d,model.chart(labels[:,i])-pos)
                max_error=max(max_error,abs(float(gains[i,0])-expected))
            # Explicit interleaved harmonic pairs, same real arithmetic as the training device.
            shift=gains[i,0]*d
            a2=torch.cat([shift*j for j in range(1,33)],1)
            c,s=a2.cos(),a2.sin()
            left,right=prior[:,::2],prior[:,1::2]
            h=torch.stack((left*c-right*s,left*s+right*c),2).flatten(1)
            check(float((h.double().norm(dim=1)-prior.double().norm(dim=1)).abs().max())<3.e-6,
                  "Rotation changed prior scale")
            q=model.net.decoder(h)
            if labels is not None:
                expected=estimate(pred-q,labels[:,i]-q)
                max_error=max(max_error,abs(float(gains[i,1])-expected))
            next_z=q+gains[i,1]*(pred-q)
        states.append(h)
        history.append(next_z)
    check(max_error<3.1e-8,"Incorrect fitted slope")
    return torch.stack(history[1:],1),torch.stack(states,1),max_error


def scores(y: np.ndarray,t: np.ndarray) -> tuple:
    err=np.square(y.astype(float)-t).mean(-1)
    check(err.shape==(len(t),5) and np.isfinite(err).all(),"Invalid held forecast")
    return err.mean(0).tolist(),digest(err)


def load(seed: int,cfg: dict,folder: Path,cache: Path,device: torch.device) -> tuple:
    record=signed(folder/"submitted.json")
    check(read(folder/"design.json")==cfg and record["design"]==sha(folder/"design.json")
          and record["models"].keys()==cfg["models"].keys(),"Incomplete predictions")
    data=run.fit.archive.retrieve(cache/f"{seed}.npz",record["models"][str(seed)])
    gates={name:torch.from_numpy(data[name+"_gains"]).to(device) for name in core.MODES}
    check(all(v.shape==(5,2) and ((v>=0)&(v<=1)).all() for v in gates.values()) and
          (gates["one_way"][:,0]==0).all() and (gates["no_phase"][:,0]==0).all() and
          torch.equal(gates["coupled"][:,1],gates["no_phase"][:,1]),"Wrong intervention")
    return data,gates


@torch.inference_mode()
def main() -> None:
    args=run.options()
    cfg,stats,training,held=run.setup(args.pilot)
    folder,cache=run.paths(args.pilot)
    src,a=run.fit.source("pilot" if args.pilot else "fit",cfg["gpu"])
    split=run.allocation(a["lengths"],args.pilot)
    check(not set(split[0][:,0]).intersection(split[1][:,0]), "Calibration video reused")
    offsets=np.r_[0,a["lengths"].cumsum()[:-1]]
    for group,(z,u) in zip(split,(training,held),strict=True):
        episode,t,start=group.T
        check(np.array_equal(offsets[episode]+t,start) and (t+25<a["lengths"][episode]).all()
              and np.array_equal(z.cpu().numpy(),a["z"][start[:,None]+np.arange(0,26,5)])
              and np.array_equal(u.cpu().numpy(),a["actions"][start[:,None]+np.arange(25)].reshape(-1,5,10)),
              "Phase or horizon mismatch")
    reports={}
    for seed in cfg["models"]:
        outputs,gates=load(int(seed),cfg,folder,cache,stats.device)
        models=run.networks(int(seed),args.pilot,stats)
        methods={}
        for mode,model in models.items():
            error=0.
            if mode in core.LEARNED:
                z,u=training
                _,_,error=replay(model,model.anchors(z[:,0]),u,gates[mode],z[:,1:])
            z,u=held
            x,h,_=replay(model,model.anchors(z[:,0].contiguous()),u,gates[mode])
            check(np.array_equal(x.cpu().numpy(),outputs[mode])
                  and np.array_equal(h.cpu().numpy(),outputs[mode+"_memory"]), "Wrong recurrence "+mode)
            values,sig=scores(outputs[mode],z[:,1:].cpu().numpy())
            methods[mode]=dict(mse=values,source=sig,slopes=gates[mode].cpu().tolist(),max_error=error)
        reports[seed]=methods
        del models
    means={k:np.mean([r[k]["mse"] for r in reports.values()],0).tolist() for k in core.MODES}
    run.fit.seal(folder/"audit.json",dict(submitted=sha(folder/"submitted.json"),cases=len(held[0]),
                 reports=reports,means=means,advance=not args.pilot and means["coupled"][4]<means["jepa"][4]),
                 args.verify)
    print("Verified imagination",len(reports),len(held[0]),flush=True)


if __name__=="__main__":
    main()
