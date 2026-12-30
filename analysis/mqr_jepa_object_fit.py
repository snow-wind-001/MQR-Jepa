"""Audit all object-training windows, scalings and optimizer schedules independently."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_object_reference as ref
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_object_fit as study

OUT = study.OUT/"training_check.json"
tape,sha = study.tape,study.sha


def expected_order(mask: np.ndarray, weight: int) -> np.ndarray:
    """Reconstruct 12 permutations of visible rows, excluding no incomplete final batches."""
    check(mask.dtype==np.bool_ and mask.ndim==1 and mask.any(), "Wrong training mask")
    eligible = np.flatnonzero(mask).astype(np.int64)
    rng = torch.Generator(device="cpu").manual_seed(73229+weight)
    return np.stack([eligible[torch.randperm(len(eligible),generator=rng).numpy()] for _ in range(12)])


def first_loss(target: np.ndarray, visible: np.ndarray) -> float:
    """Evaluate the moving-coordinate loss of the stationary initial network."""
    check(target.shape==(*visible.shape,4) and visible.dtype==np.bool_ and visible.any(),
          "Empty first update")
    y = abs(target[visible].astype(float))
    return float(np.where(y < .25,2.*y**2,y-.125).mean())


def compare(a: np.ndarray,b: np.ndarray) -> float:
    check(a.shape==b.shape and np.isfinite(b).all() and np.isfinite(a).all(), "Malformed training tensors")
    delta = float(np.abs(a.astype(float)-b).max(initial=0.))
    check(np.allclose(a,b,rtol=2.e-7,atol=1.e-7), f"Training input reconstruction failed ({delta})")
    return delta


def validate_inputs(weight: int, book: dict, panel: dict) -> tuple[dict,np.ndarray]:
    """Validate the full tensor supplied to training against frame-by-frame image geometry."""
    arrays = study.episode_arrays(weight,"fit",book)
    x = ref.assemble(*arrays,study.motion.inputs()["coefficients"]["boundary"])
    data = study.windows(*(torch.from_numpy(a) for a in arrays),study.response())
    report = {}
    for a,name in zip(data,("geometry","increments","truth","valid","visibility","start"),strict=True):
        other = ref.valid(x["initial"]) if name=="visibility" else x[name]
        report[name] = compare(a.numpy(),other)
    mask = ref.valid(x["initial"]) & x["valid"].any(1)
    check(len(mask)==20375 and panel["sources"]==4075 and panel["visible"]==int(mask.sum())
          and panel["mask"]==digest(mask), "Unaccounted training exclusions")
    steps = expected_order(mask,weight)
    check(digest(steps.ravel())==panel["batch"],"Training permutation mismatch")
    for k,key in (("static","start"),("rms","increments")):
        value = np.sqrt(np.mean(np.square(x[key][mask],dtype=float)))
        check(abs(value-panel[k])<1.e-12*max(1.,value),"Action or initial frame scale changed")
    idx = steps[0,:256]
    report.update(eligible=int(mask.sum()),updates=12*((steps.shape[1]+255)//256),
                  loss0=first_loss(x["truth"][idx],x["valid"][idx]))
    return report,steps


def validate_model(weight: int,mode: str,record: dict,report: dict,schedule: np.ndarray) -> dict:
    panel = record["panels"][str(weight)]
    settings,y = study.parameters(weight,mode,record)
    rms = panel["static" if mode=="static" else "rms"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(232049+weight)
        start = study.od.ObjectDynamics(mode,rms)
    check(study.fit.hashes(start)==settings["initial"] and rms==settings["rms"]
          and sum(a.numel() for a in start.parameters())==settings["parameters"]
          and all(np.isfinite(v).all() for v in y.values()),"Unverified starting or fitted parameters")
    trace = settings["trace"]
    n = min(256,schedule.shape[1])
    check(len(trace)==report["updates"] and trace[0]["submitted"]==digest(np.zeros((n,5,4),np.float32))
          and abs(trace[0]["loss"]-report["loss0"])<1.e-6*max(1.,report["loss0"])
          and all(np.isfinite([a["loss"],a["norm"]]).all() and a["loss"]>=0 and a["norm"]>=0
                  and len(a["submitted"])==64 for a in trace), "Invalid learning history")
    check(settings["initial"]["output.weight"]!=settings["final"]["output.weight"]
          and all(settings["initial"][k]==settings["final"][k] for k in ("initial","rms")),
          "Inactive output or changed calibration")
    return dict(parameters=settings["parameters"],record=panel["fits"][mode],
                discrepancy=abs(trace[0]["loss"]-report["loss0"]))


def version() -> dict:
    files = [Path(__file__),Path(ref.__file__),ROOT/"analysis/mqr_jepa_observer_reference.py",
             ROOT/"test_mqr_jepa_object_training_audit.py",study.OUT/"training.json"]
    return {str(path.relative_to(ROOT)):sha(path) for path in files}


def audit(verify: bool) -> None:
    source = tape.inventory()
    book = study.records(source["gpu"])
    result = dict(design=version(),checks={})
    for weight in TRAIN:
        errors,schedule = validate_inputs(weight,source,book["panels"][str(weight)])
        models = {m:validate_model(weight,m,book,errors,schedule) for m in study.od.MODES}
        result["checks"][str(weight)] = dict(inputs=errors,models=models)
        print("Checked fit inputs",weight,len(models),flush=True)
    check(result["design"]==version(), "Changed training receipts")
    study.clips.save(OUT,result,verify)
    print("Verified all object fit inputs",len(TRAIN),len(study.od.MODES),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    audit(parser.parse_args().verify)
