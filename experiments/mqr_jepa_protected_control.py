"""Run the registered JEPA controls from live PushT RGB and their own action history."""
from __future__ import annotations

import gc
from pathlib import Path
import sys
from typing import Iterator

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_protected_forecasts as study
from experiments import mqr_jepa_spatial_control as reference

old, shared, sample = reference.old, reference.shared, reference.sample
fit, rgb, sha, storage = study.fit, study.rgb, study.sha, study.storage
OUT, CACHE = fit.proof.OUT/"control", fit.CACHE.parent/"control"
PRIMARY, BASE = fit.PRIMARY, old.BASE
HOLDS = {name+"_hold":name for name in ("bounded",PRIMARY)}
SPECS = {**{k:old.Variant(k) for k in (*study.BASES,*fit.RECIPES)},
         **{PRIMARY+"_"+k:old.Variant(PRIMARY,k) for k in rgb.MEMORY},
         **{k:old.Variant(t,"off") for k,t in HOLDS.items()}}
MAIN = (BASE,"fixed","bounded","bounded_gru","bounded_instant",PRIMARY+"_reset","last")
NULLS = old.OUT/"null_controls.json"


def folders(pilot: bool) -> tuple:
    return (CACHE/"pilot",CACHE/"pilot") if pilot else (CACHE/"native",OUT)


def design(gpu: str, table: dict, plan: dict) -> dict:
    files = (Path(__file__),Path(shared.__file__),Path(study.__file__),Path(reference.__file__),
             fit.OUT/"training.json",fit.OUT/"checks.json",old.OUT/"receipts.json",old.OUT/"outcomes.json",
             NULLS, ROOT/"analysis/mqr_jepa_rgb_reference.py",ROOT/"analysis/mqr_jepa_rgb_bn_control.py",
             ROOT/"analysis/mqr_jepa_protected_control.py",ROOT/"analysis/mqr_jepa_protected_control_protocol.md",
             ROOT/"test_mqr_jepa_protected_control.py")
    check(read(old.OUT/"design.json")==old.design(gpu,table,plan) and
          sha(old.OUT/"design.json")==shared.REFERENCE,"Different reference environment")
    return dict(device=gpu,original=shared.REFERENCE,fits=sha(fit.OUT/"design.json"),step=128,
                primary=PRIMARY,main=list(MAIN),network={k:[v.trained,v.intervention,k in HOLDS]
                                                       for k,v in SPECS.items()},
                code={**fit.design(gpu)["code"],**{str(p.relative_to(ROOT)):sha(p) for p in files}})


def inputs(gpu: str) -> tuple:
    plan,_ = rgb.registered(gpu)
    table = sample.frames.groups()
    books = rgb.trained(gpu),study.trained(gpu)
    return design(gpu,table,plan),table,shared.previous(),books,old.scale_stats(plan["normalization"])


def networks(w: int, books: tuple) -> Iterator[tuple]:
    """Reload from disk for holding controls. No fit sources or labels are needed at deployment."""
    original,book = books
    data = study.normalization()
    for name in (*study.BASES,*fit.RECIPES):
        if name in study.BASES:
            model,net,_ = fit.old.restore(w,name,128,original,fit.DEVICE)
        else:
            model,net,_ = fit.restore(w,name,data,book)
        unchanged = [storage.hashes(x) for x in (model,net)]
        for k,spec in SPECS.items():
            if spec.trained==name and k not in HOLDS:
                yield k,model,net
                check(unchanged==[storage.hashes(x) for x in (model,net)],"Modified weights in deployment")
        del model,net
        if name+"_hold" in HOLDS:
            model,net,_ = fit.restore(w,name,data,book)
            reference.preserve(model)
            frozen = [storage.hashes(x) for x in (model,net)]
            yield name+"_hold",model,net
            check(frozen==[storage.hashes(x) for x in (model,net)],"Modified holding control")
            del model,net
        gc.collect()
        torch.cuda.empty_cache()


def matched(cell: dict, previous: dict) -> None:
    check(cell["origins"]==previous["origins"] and cell["weight"]==previous["weight"]
          and set(cell["arms"])==set(SPECS),"Unmatched input or method")
    for k in study.BASES:
        check(cell["arms"][k]==previous["arms"][k],"Changed original policy")
    first = cell["arms"][BASE]["receipt"]["calls"][0]
    for entry in cell["arms"].values():
        c = entry["receipt"]["calls"][0]
        check(all(c[k]==first[k] for k in ("inputs","preceding","rgb","goal","calls")),
              "Changed inputs or call budget")


@torch.inference_mode()
def collect(args) -> None:
    gpu = fit.old.bind()
    spec,table,history,books,stats = inputs(gpu)
    cache,out = folders(args.pilot)
    rgb.clips.save(out/"design.json",spec,args.verify)
    cells = shared.execute(args,cache,table,stats,SPECS,lambda w:networks(w,books),"protected control")
    for key,row in cells.items():
        matched(row,history[key])
    check((spec,table,history,books)==inputs(gpu)[:4],"Changed control inputs")
    save = rgb.clips.save if args.pilot else rgb.seal
    save(out/"receipts.json",dict(design=sha(out/"design.json"),cells=cells),args.verify)
    print("Verified protected control",len(cells),len(SPECS),flush=True)


if __name__=="__main__":
    collect(sample.launch(__doc__))
