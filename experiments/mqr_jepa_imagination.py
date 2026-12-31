"""Source-only calibration for five consecutive, reciprocal LeWM imagination steps."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha,signed
from analysis.mqr_jepa_lewm_cem import libs
from experiments import mqr_jepa_erasure_training as fit
from mqr.jepa import erasure_memory as mem
from mqr.jepa import imagination as core

data = fit.data
OUT,CACHE = data.OUT/"imagination",data.CACHE/"imagination"
SEED = 924672


def options() -> argparse.Namespace:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot",type=int,default=0)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    check(args.pilot>=0,"Positive wiring identifiers only")
    return args


def paths(pilot: int) -> tuple:
    if pilot:
        return CACHE/f"pilot{pilot}",CACHE/f"pilot{pilot}"/"arrays"
    return OUT,CACHE


def allocation(lengths: np.ndarray, pilot: int) -> tuple:
    """One legal first frame and five action blocks per distinct training video."""
    rng=np.random.default_rng(SEED)
    order=rng.permutation(len(lengths))
    starts=rng.integers(0,lengths[order]-25)
    first=(lengths.cumsum()-lengths)[order]+starts
    cases=np.c_[order,starts,first]
    cut=16 if pilot else 4096
    check(len(cases)==(32 if pilot else 6072) and len(np.unique(order))==len(order),"Unexpected clip pool")
    return cases[:cut],cases[cut:]


def setup(pilot: int) -> tuple:
    gpu=data.setup()
    torch.cuda.set_per_process_memory_fraction(.32,0)
    src,a=fit.source("pilot" if pilot else "fit",gpu)
    cal,hold=allocation(a["lengths"],pilot)
    config=design(gpu,pilot,src,cal,hold)
    z=torch.from_numpy(a["z"]).to("cuda:0")
    stats=z.new_tensor(src["scale"])
    actions=torch.from_numpy(a["actions"]).to(z.device)

    def load(table):
        start=torch.from_numpy(table[:,2]).to(z.device)
        indices=start[:,None]+torch.arange(0,26,5,device=z.device)
        controls=start[:,None]+torch.arange(25,device=z.device)
        return z[indices].contiguous(),actions[controls].reshape(len(table),5,10).contiguous()

    return config,stats,load(cal),load(hold)


def design(gpu: str,pilot: int,src: dict,train: np.ndarray,hold: np.ndarray) -> dict:
    folder = data.folders("pilot",3)[0] if pilot else data.folders("fit")[0]
    files=[Path(__file__),ROOT/"mqr/jepa/imagination.py",ROOT/"analysis/mqr_jepa_imagination_protocol.md",
           ROOT/"analysis/mqr_jepa_imagination.py",ROOT/"test_mqr_jepa_imagination.py"]
    models={}
    for seed in ((0,) if pilot else fit.SEEDS):
        location=fit.folders(seed,int(bool(pilot)))[0]
        audit=signed(location/"audit.json")
        parent=read(location/"design.json")
        check(audit["design"]==sha(location/"design.json")
              and all(m["file"]==sha(location/(name+".json")) for name,m in audit["models"].items())
              and parent["audit"]==sha(folder/"audit.json") and parent["partition"]==src["source"]
              and parent["seed"]==seed and parent["gpu"]==gpu and
              parent["pilot"]==int(bool(pilot)), "Changed observer training")
        models[str(seed)]=sha(location/"audit.json")
    return dict(sources=src["source"], inputs=sha(folder/"audit.json"), gpu=gpu, pilot=pilot,
                seed=SEED,models=models, code={str(p.relative_to(ROOT)):sha(p) for p in files},
                train=digest(train),held=digest(hold),modes=list(core.MODES),libraries=libs())


def networks(seed: int,pilot: int,stats: torch.Tensor) -> dict:
    trial=int(bool(pilot))
    world=data.model()
    chart=fit.restore("chart",seed,trial)
    observers={k:fit.restore(k,seed,trial) for k in mem.ARMS}
    return {mode:core.Coupled(world,chart,observers[core.prior_name(mode)],stats,mode)
            for mode in core.MODES}


def gains(models: dict, clips: tuple) -> dict:
    z,u=clips
    matrices={}
    for mode in core.LEARNED:
        net=models[mode]
        matrices[mode]=net.calibrate(net.anchors(z[:,0]),u,z[:,1:]).gains
    matrices["no_phase"]=matrices["coupled"].clone()
    matrices["no_phase"][:,0].zero_()
    matrices["jepa"]=z.new_zeros((5,2))
    matrices["jepa"][:,1].fill_(1.)
    matrices["ring_only"]=z.new_zeros((5,2))
    return matrices


def observed_forecasts(models: dict, calibration: dict, current: torch.Tensor, u: torch.Tensor) -> dict:
    """Blind prediction from an initial observation and a conditional command sequence."""
    output={}
    for name,net in models.items():
        y=net(net.anchors(current),u,calibration[name])
        check(torch.equal(y.gains,calibration[name]) and torch.isfinite(y.code).all(),"Unexpected fit")
        output[name]=y.code.cpu().numpy()
        output[name+"_memory"]=y.memory.cpu().numpy()
    return output


@torch.inference_mode()
def main() -> None:
    args=options()
    cfg,stats,training,held=setup(args.pilot)
    folder,cache=paths(args.pilot)
    fit.seal(folder/"design.json",cfg,False)
    cells={}
    for s in cfg["models"]:
        models=networks(int(s),args.pilot,stats)
        w=gains(models,training)
        table=observed_forecasts(models,w,held[0][:,0].contiguous(),held[1])
        table.update({k+"_gains":x.cpu().numpy() for k,x in w.items()})
        cells[s]=fit.archive.retain(cache/(s+".npz"),table,args.verify)
        del models,table
        torch.cuda.empty_cache()
        print("Submitted coupled imagination",s,len(held[0]),flush=True)
    check(all(sha(ROOT/k)==v for k,v in cfg["code"].items()),"Code drift")
    fit.seal(folder/"submitted.json",dict(design=sha(folder/"design.json"),models=cells),args.verify)


if __name__=="__main__":
    main()
