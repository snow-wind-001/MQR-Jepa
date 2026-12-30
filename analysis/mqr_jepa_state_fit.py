"""Audit sample order, initialization, gate training and the unmodified GRU anchor."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_object_fit as verified
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_state_fit as study

sha,old = study.sha,study.old
OUT = study.OUT/"training_check.json"


def version() -> dict:
    files = (Path(__file__),ROOT/"test_mqr_jepa_state_training_audit.py",study.OUT/"training.json")
    return {**verified.version(), **{str(f.relative_to(ROOT)):sha(f) for f in files}}


def verify_record(facts: dict, anchor: dict, inputs: dict, variant: str) -> None:
    """Ensure GRU reproducibility and equal trainable initialization before the first write."""
    if variant=="global_gru":
        check({**facts,"mode":"gru"}==anchor,"Unmatched GRU trace")
    first,last = facts["initial"],facts["final"]
    study.common(first,anchor["initial"])
    check(set(first)==set(last) and facts["rms"]==anchor["rms"] and facts["mode"]==variant
          and facts["parameters"]==anchor["parameters"]==35300
          and all(first[k]==last[k] for k in ("rms","initial"))
          and all(first[k]!=last[k] for k in ("output.weight","cell.weight_ih","input.weight")),
          "Changed model geometry or missing updates")
    trace = facts["trace"]
    check(len(trace)==inputs["updates"] and trace[0]["submitted"]==digest(np.zeros((256,5,4),np.float32))
          and abs(trace[0]["loss"]-inputs["loss0"])<1.e-6
          and all(len(r["submitted"])==64 and np.isfinite([r["norm"],r["loss"]]).all()
                  and r["norm"]>=0. and r["loss"]>=0. for r in trace), "Invalid update receipt")


def audit(verify: bool) -> None:
    tape = old.tape.inventory()
    parent = old.records(tape["gpu"])
    receipt = study.records(tape["gpu"])
    result = dict(design=version(),checks={})
    for weight in TRAIN:
        stem = parent["panels"][str(weight)]
        panel = receipt["panels"][str(weight)]
        check(all(panel[k]==stem[k] for k in ("rms","mask","batch")),"Changed training grid")
        anchor,_ = old.parameters(weight,"gru",parent)
        inputs,_ = verified.validate_inputs(weight,tape,stem)
        rows = result["checks"][str(weight)] = dict(inputs=inputs,models={})
        for mode in study.sr.MODES:
            facts,params = study.parameters(weight,mode,receipt)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(232049+weight)
                initial = study.sr.StateRotation(mode,stem["rms"])
            check(study.fit.hashes(initial)==facts["initial"]
                  and all(np.isfinite(a).all() for a in params.values()),"Wrong initial state or invalid weights")
            verify_record(facts,anchor,inputs,mode)
            rows["models"][mode] = dict(trainable=facts["parameters"],steps=len(facts["trace"]),
                record=panel["fits"][mode],changed=[k for k,v in facts["final"].items() if facts["initial"][k]!=v])
        print("Checked matched training inputs",weight,len(rows["models"]),flush=True)
    check(result["design"]==version(),"Training record changed")
    study.clips.save(OUT,result,verify)
    print("Verified state fit audit",len(TRAIN),len(study.sr.MODES),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    audit(cli.parse_args().verify)
