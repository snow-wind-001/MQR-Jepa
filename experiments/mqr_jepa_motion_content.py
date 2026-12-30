"""Commit motion forecasts, Direct plans and actor responses in the public latent coordinates."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_motion_training as checked
from analysis.mqr_jepa_intact_audit import TRAIN,check,read
from experiments import mqr_jepa_motion_training as train

old,fit,sha = train.history,train.fit,train.sha
OUT,CACHE = train.OUT/"forecasts.json",train.CACHE/"forecasts"
VARIANTS = {**{k:old.Variant(k) for k in ("frozen",*train.RECIPES)},
            **{"ring_"+k:old.Variant("ring",k) for k in ("reset","swap","off","current")},
            **{k+"_"+v:old.Variant(k,stimulation=v)
               for k in ("frozen","ring") for v in ("neutral","mismatch","reverse")}}
MATCHED = tuple(k for k,s in VARIANTS.items() if s.stimulation=="actual")


def design() -> dict:
    paths = (Path(__file__),checked.OUT,train.OUT/"training.json",old.OUT,
             ROOT/"analysis/mqr_jepa_motion_control_protocol.md",
             ROOT/"analysis/mqr_jepa_motion_content.py",ROOT/"analysis/mqr_jepa_motion_scores.py",
             ROOT/"analysis/mqr_jepa_predictor_content.py",ROOT/"analysis/mqr_jepa_predictor_forecasts.py",
             ROOT/"test_mqr_jepa_motion_content.py",ROOT/"test_mqr_jepa_motion_scores.py")
    return dict(code={**train.design()["code"],**{str(f.relative_to(ROOT)):sha(f) for f in paths}},
                variants={k:asdict(v) for k,v in VARIANTS.items()},micro=fit.MICRO)


def trained(gpu: str) -> dict:
    training = train.training(gpu)
    audit = read(checked.OUT)
    check(audit["training"]==sha(train.OUT/"training.json") and
          set(audit["weights"])==set(map(str,TRAIN)) and
          all(set(a["methods"])==set(train.RECIPES) for a in audit["weights"].values()),
          "Incomplete training check")
    return training


def nets(w: int, book: dict) -> dict:
    return dict(frozen=train.pm.MotionMemory("frozen").eval().to(fit.DEVICE),
                **{k:train.restore(w,k,book) for k in train.RECIPES})


def behavior(outputs: dict, n: int) -> None:
    check(set(outputs)==set(VARIANTS),"Missing comparison")
    frozen = outputs["frozen"]
    for name,rows in outputs.items():
        check(rows["roll"].shape==(n,7,192) and all(np.isfinite(t).all() for t in rows.values()),
              "Invalid forecast")
        if name in MATCHED:
            check(set(rows)==set(frozen) and np.array_equal(rows["issued"][:,0],frozen["issued"][:,0])
                  and np.array_equal(rows["response"],frozen["response"])
                  and np.array_equal(rows["projected"],frozen["projected"]),
                  "Early intervention or changed targets")
        else:
            check(set(rows)=={"roll"},"Unexecuted labels used by an action intervention")
    check(all(np.array_equal(outputs["ring_off"][k],v) for k,v in frozen.items()),"Disable failed")
    for key,t in (("issued",3),("plan",2),("roll",2)):
        check(np.array_equal(outputs["ring"][key][:,:t],outputs["ring_swap"][key][:,:t]),
              "Write order leaked into earlier commands")


def submit(verify: bool) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    training = trained(gpu)
    inputs,raw,sources = old.training()
    prior = read(old.OUT)
    check(prior["code"]==old.versions() and prior["sources"]==sources["windows"][4480:]
          and len({e for e,t in prior["sources"]})==372,"Changed diagnostic set")
    receipt = dict(design=design(),gpu=gpu,origins=prior["sources"],weights={})
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            panel = inputs["weights"][str(w)]
            model = fit.checkpoint(w,panel)
            readers = nets(w,training)
            before = [fit.hashes(n) for n in (model,*readers.values())]
            batch = fit.features(w,"evaluation",panel,raw)
            outputs,record = {},{}
            for k,v in VARIANTS.items():
                data = old.submit(model,readers[v.trained],v,batch,sources["normalization"])
                outputs[k] = data
                record[k] = fit.retain(CACHE/f"{w}-{k}.npz",data,verify)
                if v.trained=="frozen":
                    check(record[k]==prior["panels"][str(w)][k],"Changed frozen control")
                print("Submitted motion content",w,k,flush=True)
            behavior(outputs,372)
            check([fit.hashes(n) for n in (model,*readers.values())]==before,"Learning at evaluation")
            receipt["weights"][str(w)] = record
            del readers,model,batch,outputs
            torch.cuda.empty_cache()
    check(receipt["design"]==design(),"Changed forecast audit")
    train.clips.save(OUT,receipt,verify)
    print("Verified motion content",len(TRAIN),len(VARIANTS),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    submit(cli.parse_args().verify)
