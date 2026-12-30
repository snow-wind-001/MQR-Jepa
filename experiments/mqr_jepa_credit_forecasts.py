"""Commit E1 predictions and next-action responses under explicit timing interventions."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_action_credit as train

fit, old, sha = train.fit, train.old.history, train.sha
OUT, CACHE = train.OUT / "forecasts", train.CACHE / "forecasts"
VARIANTS = {**{k:old.Variant(k) for k in ("frozen",*train.RECIPES)},
            **{"ring_"+k:old.Variant("ring",k) for k in ("reset","swap","current","off")}}
ARMS = tuple(VARIANTS)


def trained(gpu: str) -> dict:
    book = train.training(gpu)
    proof = train.verified.verified(train.OUT / "checked.json")
    check(proof["training"] == sha(train.OUT/"training.json")
          and set(proof["weights"]) == set(map(str,TRAIN))
          and all(set(x) == set(train.RECIPES) for x in proof["weights"].values()),
          "Training has not been checked independently")
    return book


def design(gpu: str) -> dict:
    files = [Path(__file__), ROOT/"analysis/mqr_jepa_credit_forecasts.py",
             ROOT/"analysis/mqr_jepa_credit_path.py", ROOT/"analysis/mqr_jepa_credit_path_protocol.md",
             ROOT/"test_mqr_jepa_credit_forecasts.py", ROOT/"analysis/mqr_jepa_predictor_content.py",
             ROOT/"analysis/mqr_jepa_motion_content.py", ROOT/"analysis/mqr_jepa_predictor_forecasts.py",
             train.OUT/"training.json", train.OUT/"checked.json", train.prior.OUT]
    return dict(training=train.design(gpu), code={str(f.relative_to(ROOT)):sha(f) for f in files},
                variants={k:asdict(v) for k,v in VARIANTS.items()}, primary="ring", sources=372)


def nets(w: int, book: dict) -> dict:
    return {"frozen":train.pm.MotionMemory("frozen").to(fit.DEVICE).eval(),
            **{k:train.restore(w,k,book) for k in train.RECIPES}}


def behavior(group: dict) -> None:
    check(set(group) == set(ARMS) and len(group) == 17, "Missing forecasts")
    base, primary = group["frozen"], group["ring"]
    for data in group.values():
        check(data.keys() == base.keys() and np.array_equal(data["issued"][:,0],base["issued"][:,0])
              and all(np.isfinite(a).all() for a in data.values()), "Bad forecast or first action")
        check(np.array_equal(data["response"],base["response"]) and
              np.array_equal(data["projected"],base["projected"]), "Changed teacher images or output")
    check(all(digest(group["ring_off"][k]) == digest(v) for k,v in base.items()),
          "Disabled memory differs from Direct")
    for method, length in (("ring_reset",1),("ring_swap",2)):
        for field in ("roll","mismatch","plan","issued","actor"):
            n = length + int(field == "issued")
            check(np.array_equal(group[method][field][:,:n],primary[field][:,:n]),
                  "Premature effect of "+method)


@torch.inference_mode()
def submit(verify: bool) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    book = trained(gpu)
    inventory, raw, plan, _ = train.inputs(gpu)
    prior = read(train.prior.OUT)
    layout = design(gpu)
    train.clips.save(OUT/"design.json",layout,verify)
    record = dict(design=sha(OUT/"design.json"), origins=plan["windows"][4480:], weights={})
    check(prior["origins"] == record["origins"] and prior["design"] == train.prior.design(),
          "Mismatched motion forecasts")
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            panel = inventory["weights"][str(w)]
            model = fit.checkpoint(w,panel)
            methods = nets(w,book)
            inputs = fit.features(w,"evaluation",panel,raw)
            original = [fit.hashes(net) for net in (model,*methods.values())]
            entries = record["weights"][str(w)] = {}
            outputs = {}
            for key, spec in VARIANTS.items():
                net = methods[spec.trained]
                data = old.submit(model,net,spec,inputs,plan["normalization"])
                if key == "frozen" or key.startswith("stop_"):
                    origin = key.removeprefix("stop_")
                    check({k:digest(v) for k,v in data.items()} == prior["weights"][str(w)][origin],
                          "Blocked-gradient forecast no longer reproduces the previous model")
                wrong = replace(spec,stimulation="mismatch")
                data["mismatch"] = old.submit(model,net,wrong,inputs,plan["normalization"])["roll"]
                outputs[key] = data
                entries[key] = fit.retain(CACHE/f"{w}-{key}.npz",data,verify)
                print("Submitted actor credit forecasts",w,key,flush=True)
            behavior(outputs)
            check(original == [fit.hashes(net) for net in (model,*methods.values())],
                  "Deployment changed parameters")
            del model,net,methods,outputs,inputs,data
            torch.cuda.empty_cache()
    check(layout == design(gpu) and book == trained(gpu), "Different fitted memories")
    train.verified.seal(OUT/"submitted.json",record,verify)
    print("Verified actor forecast submissions",len(TRAIN),len(ARMS),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    submit(parser.parse_args().verify)
