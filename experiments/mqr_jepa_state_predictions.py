"""Submit prediction sequences before measuring pose error and cross-source retrieval."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_state_fit as validation
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_object_predictions as common
from experiments import mqr_jepa_state_fit as trained

sr, old, fit, sha = trained.sr, trained.old, trained.fit, trained.sha
OUT, CACHE, PRIMARY = trained.OUT, trained.CACHE, trained.PRIMARY
MODES = {m:(m,"keep") for m in sr.MODES}
for scope in ("global_ring",PRIMARY):
    MODES.update({scope+"_"+k:(scope,k) for k in (*sr.INTERVENTIONS[1:],"wrong")})


def design() -> dict:
    files = (Path(__file__),OUT/"training.json",validation.OUT, ROOT/"analysis/mqr_jepa_state_predictions.py",
             ROOT/"analysis/mqr_jepa_state_reference.py",ROOT/"analysis/mqr_jepa_object_content.py",
             ROOT/"test_mqr_jepa_state_predictions.py",old.OUT/"predictions.json",old.OUT/"scores.json",
             old.OUT/"content.json")
    return dict(variants={k:list(v) for k,v in MODES.items()},training=trained.design(),prior=common.design(),
                code={**validation.version(),**{str(f.relative_to(ROOT)):sha(f) for f in files}})


def path(w: int, view: str) -> Path:
    check(w in TRAIN and view in ("teacher","decoded"),"Wrong model or view")
    return CACHE/f"{w}-forecast-{view}.npz"


@torch.inference_mode()
def propose(models: dict, geometry: torch.Tensor, dz: torch.Tensor, visible: torch.Tensor) -> dict:
    """Only a five-block command path and model-generated differences are passed to the readers."""
    check(set(models)==set(sr.MODES) and visible.shape==(len(geometry),) and visible.dtype==torch.bool,
          "Incomplete reader set or malformed visibility")
    results = {"valid":visible.cpu().numpy()}
    wrong = common.mismatched(dz)
    for key,(variant,method) in MODES.items():
        history = wrong if method=="wrong" else dz
        prediction = models[variant](geometry,history,"keep" if method=="wrong" else method)
        for k,v in zip(("pose","states","code"),prediction,strict=True):
            check(torch.isfinite(v).all(),"Nonfinite state reader")
            results[key+"_"+k] = v.cpu().numpy()
    return results


def run(verify: bool, pilot: bool) -> None:
    from analysis import mqr_jepa_patch_measure as scored
    import cv2

    cv2.setNumThreads(1)
    gpu = fit.bind()
    book = trained.records(gpu)
    source = old.tape.inventory()
    masks = scored.inventory()
    check(gpu==source["gpu"]==masks["gpu"] and read(validation.OUT)["design"]==validation.version(),
          "Unaudited training or masks")
    report = dict(design=design(),gpu=gpu,records={})
    raw = read(old.OUT/"predictions.json")
    check(raw["design"]==common.design(),"Prior forecast drift")
    for w in TRAIN:
        models = {m:trained.restore(w,m,book) for m in sr.MODES}
        initial = [fit.hashes(t) for t in models.values()]
        images,u,z,path0 = old.episode_arrays(w,"fit" if pilot else "evaluation",source,pilot)
        views = {"teacher":images[:,1:6]}
        if not pilot:
            views["decoded"] = common.decoded_initial(w,masks)
        row = report["records"][str(w)] = {}
        for view,x in views.items():
            geometry,_,dz,ok = common.causal_arrays(
                *(torch.as_tensor(a,device=fit.DEVICE) for a in (x,u,z,path0)),old.response())
            result = propose(models,geometry,dz,ok)
            if pilot:
                print("Verified moving-frame pilot",len(MODES),flush=True)
                return
            hashes = row[view] = fit.retain(path(w,view),result,verify)
            anchor = raw["records"][str(w)][view]
            check(hashes["valid"]==anchor["valid"] and all(hashes["global_gru_"+k]==anchor["gru_"+k]
                  for k in ("pose","states","code")), "Different GRU evaluation")
            print("Submitted moving-frame forecasts",w,view,flush=True)
        check(initial==[fit.hashes(t) for t in models.values()],"Weights changed while scoring")
    check(report["design"]==design(),"Changed design")
    trained.clips.save(OUT/"predictions.json",report,verify)
    print("Verified state submissions",len(TRAIN),len(MODES),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    g = cli.add_mutually_exclusive_group()
    g.add_argument("--pilot",action="store_true")
    g.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    run(args.verify,args.pilot)
