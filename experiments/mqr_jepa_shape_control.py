"""Apply the short shape and rotation models to live PushT images at t=0 and t=25."""
from __future__ import annotations

import gc
from pathlib import Path
import sys
from typing import Iterator

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_protected_control as control
from experiments import mqr_jepa_shape_forecasts as study

training, old, shared, sample = study.training, control.old, control.shared, control.sample
rgb, sha, storage, fit = study.rgb, study.sha, study.fit.storage, study.fit
OUT, CACHE = training.OUT/"control", training.CACHE/"control"
PRIMARY = fit.PRIMARY
MODELS = {("rotated_"+model if group=="rotated" else model):(group,model)
          for group, names in training.NAMES.items() for model in names}
HOLDS = dict(control.HOLDS)
SPECS = {**{k:old.Variant(k) for k in MODELS},
         **{PRIMARY+"_"+k:old.Variant(PRIMARY,k) for k in rgb.MEMORY},
         **{k:old.Variant(t,"off") for k,t in HOLDS.items()}}
MAIN = ("bounded","bounded_gru","bounded_instant",PRIMARY+"_reset","rotated_"+PRIMARY,"code_ring","last")


def folders(pilot: bool) -> tuple:
    return (CACHE/"pilot",)*2 if pilot else (CACHE/"native",OUT)


def design(gpu: str, table: dict, plan: dict, marker: dict, stats) -> dict:
    files = (Path(__file__), Path(control.__file__), Path(shared.__file__), Path(study.__file__),
             Path(control.reference.__file__), ROOT/"analysis/mqr_jepa_shape_control.py",
             ROOT/"test_mqr_jepa_shape_control.py", ROOT/"analysis/mqr_jepa_protected_control.py",
             ROOT/"analysis/mqr_jepa_rgb_bn_control.py", ROOT/"analysis/mqr_jepa_rgb_reference.py",
             ROOT/"analysis/mqr_jepa_protected_control_protocol.md", training.OUT/"paired.json",
             old.OUT/"receipts.json", old.OUT/"outcomes.json", control.NULLS)
    check(read(old.OUT/"design.json")==old.design(gpu,table,plan) and
          sha(old.OUT/"design.json")==shared.REFERENCE, "Changed physical evaluation")
    records, sources = {}, {}
    for group in training.VIEWS:
        with training.scope(group, gpu) as view:
            spec = fit.design(gpu)
            check(read(fit.OUT/"design.json") == spec, "Changed training specification")
            sources.update(spec["code"])
            records[group] = dict(view=view, training=marker["views"][group]["training"],
                                  buffers=sum(v.numel()*v.element_size()
                                              for v in training.front(training.release(gpu)[2],view).buffers()))
    sources.update({str(p.relative_to(ROOT)):sha(p) for p in files})
    return dict(gpu=gpu, reference=shared.REFERENCE, code=sources, models=records, step=128,
                primary=PRIMARY, main=list(MAIN), scale=digest(stats),
                arms={k:[v.trained,v.intervention,k in HOLDS] for k,v in SPECS.items()})


def inputs(gpu: str) -> tuple:
    plan,_ = rgb.registered(gpu)
    table = sample.frames.groups()
    marker = study.parents(gpu)
    stats = old.scale_stats(plan["normalization"])
    books = {}
    for group in training.VIEWS:
        with training.scope(group,gpu):
            books[group] = study.previous.trained(gpu)
    return design(gpu,table,plan,marker,stats),table,shared.previous(),books,stats


def matched(cell: dict, previous: dict) -> None:
    check(cell["weight"]==previous["weight"] and cell["origins"]==previous["origins"] and
          set(cell["arms"])==set(SPECS), "Unmatched source or model")
    original = previous["arms"][old.BASE]["receipt"]["calls"][0]
    for record in cell["arms"].values():
        initial = record["receipt"]["calls"][0]
        check(all(initial[k]==original[k] for k in ("inputs","preceding","rgb","goal","calls")),
              "Changed task, history, scale or model calls")


def networks(gpu: str, w: int, books: dict) -> Iterator[tuple]:
    """Use a separate instance for the frozen-image interventions."""
    data = study.previous.normalization()
    for key,(group,name) in MODELS.items():
        with training.scope(group,gpu):
            for held in ((False,True) if key+"_hold" in HOLDS else (False,)):
                model,net,_ = fit.restore(w,name,data,books[group])
                if held:
                    control.reference.preserve(model)
                hashes = [storage.hashes(m) for m in (model,net)]
                for label,spec in SPECS.items():
                    if spec.trained==key and (label in HOLDS)==held:
                        yield label,model,net
                        check([storage.hashes(m) for m in (model,net)]==hashes, "Runtime weight change")
                del model,net
        gc.collect()
        torch.cuda.empty_cache()


@torch.inference_mode()
def collect(args) -> None:
    gpu = fit.old.bind()
    spec,table,history,books,stats = inputs(gpu)
    cache,out = folders(args.pilot)
    rgb.clips.save(out/"design.json",spec,args.verify)
    cells = shared.execute(args,cache,table,stats,SPECS,lambda w:networks(gpu,w,books),"shape control")
    for key,cell in cells.items():
        matched(cell,history[key])
    check((spec,table,history,books)==inputs(gpu)[:4], "Changed physical inputs")
    save = rgb.clips.save if args.pilot else rgb.seal
    save(out/"receipts.json",dict(design=sha(out/"design.json"),cells=cells),args.verify)
    print("Verified shape control",len(cells),len(SPECS),flush=True)


if __name__ == "__main__":
    collect(sample.launch(__doc__))
