"""After deployment only, reimagine both contact directions under their issued plans."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_object_control as checked
from analysis.mqr_jepa_intact_audit import TRAIN,check,digest,read
from experiments import mqr_jepa_object_control as control

sha,fit,study = control.sha,control.fit,control.study
OUT,CACHE = control.OUT/"sensitivity",control.CACHE/"sensitivity"
PROTOCOL = control.gradient.PROTOCOL
FORKS = ("ring","opposite")
READERS = ("fixed","updated","path_ring","path_fifo")


def design() -> dict:
    files = (Path(__file__),PROTOCOL,Path(control.__file__),Path(checked.__file__),
             ROOT/"analysis/mqr_jepa_object_sensitivity.py",ROOT/"test_mqr_jepa_object_sensitivity.py",
             checked.OUT,control.OUT/"receipts.json",control.OUT/"design.json")
    return {str(k.relative_to(ROOT)):sha(k) for k in files}


def inventory(gpu: str) -> tuple:
    table = control.observer.frames.groups()
    spec = control.design(table,gpu)
    receipt = read(control.OUT/"receipts.json")
    check(read(control.OUT/"design.json")==spec and receipt["design"]==sha(control.OUT/"design.json")
          and read(checked.OUT)["submissions"]==sha(control.OUT/"receipts.json")
          and set(receipt["cells"])=={k for k,v in table.items() if v["panel"] in checked.physical.PANELS},
          "Unverified prior deployments")
    return {k:table[k] for k in receipt["cells"]},receipt["cells"]


def preceding(f,origins: list,signature: str) -> np.ndarray:
    """Validate the five issued commands preceding the solve, and keep only the last."""
    offsets = f["ep_offset"][:].ravel()
    result = np.zeros((len(origins),5,2),np.float32)
    for i,(e,t) in enumerate(origins):
        if t:
            end = int(offsets[e])+t
            n = min(t,5)
            result[i,-n:] = np.nan_to_num(f["action"][end-n:end])
    check(digest(result)==signature,"Not the actual prior action")
    return result[:,-1].copy()


def normal(plan: np.ndarray,scale) -> np.ndarray:
    """Normalize issued float32 commands using the original development statistics."""
    check(plan.dtype==np.float32 and plan.shape==(len(plan),25,2) and np.isfinite(plan).all(),
          "Physical paths required")
    return scale.transform(plan.reshape(-1,2)).reshape(-1,5,10)


@torch.inference_mode()
def submit(model,reference,nets: dict,scale,views: dict,last: np.ndarray,device: str,
           response: control.cp.od.Motion) -> dict:
    """No actual arrival measurement is a function argument of the post-hoc scorer."""
    def tensor(x):
        return torch.as_tensor(x,device=device)
    od = control.cp.od
    z = tensor(views["start"])
    frozen = tensor(views["path"])
    check(torch.equal(frozen,reference.imagine(model,z,tensor(views["commands"]))),
          "Different nominal contact forecast")
    initial = tensor(views["cls_late"]).double()
    output = {}
    for fork in FORKS:
        plan = views["plan_"+fork]
        cmd = normal(plan,scale)
        forecast = study.tape.tokens.forecast(model,z,tensor(cmd))
        check(torch.equal(forecast,reference.imagine(model,z,tensor(cmd))),"Replanning inconsistency")
        geom = od.geometry(od.trajectory(initial,tensor(last).double(),tensor(plan).double(),response))
        output[fork+"_forecast"] = forecast.cpu().numpy()
        output[fork+"_command"] = cmd
        for label in READERS:
            k = "ring" if label in ("fixed","updated") else label
            dz = od.increments(z,forecast if label=="updated" else frozen).double()
            value = nets[k](geom,dz).pose[:,-1]
            output[fork+"_"+label] = value.cpu().numpy()
    check(all(np.isfinite(x).all() for x in output.values()),"Invalid sensitivity forecast")
    return output


@torch.inference_mode()
def run(verify: bool,pilot: bool) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    gpu = control.base.e1.bind_gpu()
    table,signatures = inventory(gpu)
    spec = design()
    scales = control.observer.cached.scaling(None,control.observer.frames.groups())
    panel = control.observer.study.inputs()[2]
    trained = study.records(gpu)
    reference = study.tape.tokens.PredictorFusion("frozen").eval().to(fit.DEVICE)
    result = dict(design=spec,gpu=gpu,cells={})
    response = study.response()
    with h5py.File(study.clips.SOURCE,"r") as archive,sdpa_kernel_context("math"):
        for w in TRAIN:
            model = fit.checkpoint(w,panel["weights"][str(w)])
            nets = {k:study.restore(w,k,trained).double() for k in ("ring","path_ring","path_fifo")}
            before = [fit.hashes(v) for v in (model,*nets.values())]
            for key,meta in sorted(table.items()):
                if meta["weight"]!=w:
                    continue
                case = checked.case_receipt(key,signatures[key])
                baseline = control.physical.baseline(key,meta)
                # The prior was fixed before any command proposal in the control study.
                last = preceding(archive,case["origins"],baseline["trace"]["initial_history_sha256"])
                raw = fit.retrieve(control.CACHE/key/"initial.npz",case["first"])
                views = {k:raw[k] for k in ("start","commands","path","cls_late","plan_ring","plan_opposite")}
                proposal = submit(model,reference,nets,scales[meta["panel"]],views,last,fit.DEVICE,response)
                if pilot:
                    print("Verified opposite path pilot",len(last),flush=True)
                    return
                result["cells"][key] = fit.retain(CACHE/(key+".npz"),dict(last=last,**proposal),verify)
                print("Submitted opposite path",key,flush=True)
            check([fit.hashes(v) for v in (model,*nets.values())]==before,"Networks changed")
            del model,nets
            gc.collect()
            torch.cuda.empty_cache()
    check(len(result["cells"])==36 and spec==design(),"Different deployment receipts")
    study.clips.save(OUT/"forecasts.json",result,verify)
    print("Verified opposite forecasts",len(result["cells"]),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--pilot",action="store_true")
    mode.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    run(args.verify,args.pilot)
