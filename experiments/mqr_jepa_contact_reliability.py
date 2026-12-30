"""Prequential check of protected contact readouts on identical issued actions."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_contact_online as common
from experiments import mqr_jepa_state_fit as state
from mqr.jepa import contact_reliability as policy

fit,sha,clips = common.fit,common.sha,common.clips
OUT,CACHE = common.OUT/"reliability",common.CACHE/"reliability"
PROTOCOL = ROOT/"analysis/mqr_jepa_contact_reliability_protocol.md"
VARIANTS = ("local_ring","local_gru","local_last","local_plane","local_sum","global_ring","path_ring")
STUDIES = {**{k:(k,"keep") for k in VARIANTS},
           **{"alter_"+k:("local_ring",k) for k in ("swap","reset","no_dream")}}
BLENDS = {**{"to_"+k:(k,"adaptive") for k in STUDIES},
          **{"only_"+k:(k,"endpoint") for k in STUDIES},
          **{"mix_"+k:("local_ring",k) for k in ("equal","mismatch","once","reverse","grouped")}}
METHODS = (*policy.ARMS,*BLENDS)
PRIMARY = ("protected","to_local_ring")


def versions() -> dict:
    files = (Path(__file__),PROTOCOL,Path(policy.__file__),ROOT/"analysis/mqr_jepa_contact_reliability.py",
             ROOT/"analysis/mqr_jepa_contact_confidence.py",ROOT/"analysis/mqr_jepa_state_reference.py",
             ROOT/"analysis/mqr_jepa_object_reference.py",ROOT/"test_mqr_jepa_contact_reliability.py",
             ROOT/"test_mqr_jepa_contact_confidence.py",ROOT/"test_mqr_jepa_contact_reliability_audit.py",
             ROOT/"analysis/mqr_jepa_contact_online_results.md",common.OUT/"scores.json",
             common.OUT/"forecasts.json",state.OUT/"scores.json",state.OUT/"training.json")
    return {**common.versions(),**state.design()["code"],**{str(p.relative_to(ROOT)):sha(p) for p in files}}


def paths(pilot: bool) -> tuple:
    return (CACHE/"pilot",OUT/"pilot") if pilot else (CACHE,OUT)


def create(device: str) -> dict:
    return {**{k:policy.Reader(k,device) for k in policy.ARMS},
            **{k:policy.Mixer(mode,device) for k,(_,mode) in BLENDS.items()}}


def evaluate(p, action: np.ndarray, response, models: dict) -> tuple:
    u = torch.as_tensor(action,device=p.nominal.device)
    g,dz = policy.online.geometry(p,u,response)
    x = policy.online.encode(models["ring"],g,dz,models["gru"])
    candidates = {k:models[net](g,dz,method=rule).pose[:,-1] for k,(net,rule) in STUDIES.items()}
    return x,candidates


def submit(agents: dict, x: policy.online.Encoding, alternatives: dict) -> tuple:
    """All predictions use one actual path. There are no labels available at submission."""
    pending,data = {},{}
    for name,agent in agents.items():
        if name in BLENDS:
            p = agent.submit(x.pose,alternatives[BLENDS[name][0]])
            data[name] = p.value
        else:
            p = agent.submit(x)
            data[name] = p.deployed
            data[name+"_raw"] = p.raw
            data[name+"_primary"] = p.primary
            if p.trial is not None:
                data[name+"_trial"] = p.trial
                data[name+"_challenger"] = p.challenger
            check(torch.allclose(p.deployed,agent.snapshot()(x),atol=1.e-12,rtol=1.e-12),
                  "Controller and scoring coefficients differ")
        pending[name] = p
    check(set(pending)==set(METHODS),"Missing arm")
    return pending,{k:t.cpu().numpy().copy() for k,t in data.items()}


@torch.no_grad()
def collect(verify: bool, pilot: bool) -> None:
    import h5py
    import hdf5plugin  # noqa: F401

    gpu = common.old.base.e1.bind_gpu()
    cache,out = paths(pilot)
    book,schedule = common.sources()
    old = read(common.OUT/"forecasts.json")
    check(old["code"]==common.versions() and old["gpu"]==gpu,"Changed original forecasts")
    training = state.records(gpu)
    response = common.old.study.response()
    report = dict(gpu=gpu,code={} if pilot else versions(),methods=list(METHODS),cells={})
    with h5py.File(clips.SOURCE,"r") as archive:
        for w in TRAIN:
            params = {**common.models(w,gpu),**{k:state.restore(w,k,training).double() for k in VARIANTS}}
            saved = [fit.hashes(v) for v in params.values()]
            for panel in common.PANELS:
                agents = create(fit.DEVICE)
                for key in schedule[w,panel]:
                    ref = old["cells"][key]
                    case = common.pilot.original.case_receipt(key,book[key])
                    p,issued = common.opening(key,case,archive,fit.DEVICE)
                    check(digest(issued)==ref["issued"],"Different first prefix")
                    x,candidates = evaluate(p,issued,response,params)
                    pending,record = submit(agents,x,candidates)
                    before = fit.retain(cache/key/"submitted.npz",record,verify)
                    check(all(before[a]==ref["before"][b+"_forecast"] for a,b in
                              (("frozen","frozen"),("raw","single"),("raw_double","double"))),
                          "Previous readout not reproduced")
                    y,valid = common.arrival(key,case,p,issued)
                    check(digest(y.cpu().numpy())==ref["after"]["y"] and
                          digest(valid.cpu().numpy())==ref["after"]["valid"],"Different supervisor")
                    logs = {k:s.observe(pending[k],y,valid) for k,s in agents.items()}
                    report["cells"][key] = dict(issued=digest(issued),before=before,logs=logs)
                    print("Submitted contact reliability",key,flush=True)
                check(saved==[fit.hashes(v) for v in params.values()],"Modified contact model")
                if pilot:
                    break
            if pilot:
                break
    check(len(report["cells"])==(6 if pilot else 36) and (pilot or report["code"]==versions()),
          "Incomplete or changed experiment")
    clips.save(out/"forecasts.json",report,verify)
    print("Verified contact reliability",len(report["cells"]),len(METHODS),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot",action="store_true")
    mode.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    collect(args.verify,args.pilot)
