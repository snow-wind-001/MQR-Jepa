"""A separately registered readout intervention at the same full training weights."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_predictor_confirmation as audit
from analysis import mqr_jepa_predictor_source_signs as conditional
from analysis.mqr_jepa_intact_audit import read, check, digest

study, replay = audit.study, audit.replay
physical, e1, fit = study.physical, study.e1, study.fit
NAME = "multi_ring_current"
BASE = ("frozen",study.PRIMARY,"multi_ring_reset")
PROTOCOL = ROOT/"analysis/mqr_jepa_predictor_current_protocol.md"


def additional() -> dict:
    files = (Path(__file__),PROTOCOL,Path(conditional.__file__),conditional.PROTOCOL,
             ROOT/"test_mqr_jepa_predictor_source_signs.py",ROOT/"test_mqr_jepa_predictor_current.py")
    return {str(p.relative_to(ROOT)):e1.sha256_file(p) for p in files}


def bind(folder: Path, selection: str, create: bool) -> dict:
    design = dict(primary=selection,files=additional(),name=NAME,references=list(BASE))
    spec = study.panel.selection(folder,selection)["design"]
    target = folder/"auxiliary.json"
    if create:
        check(not (folder/"receipts.json").exists() and not (folder/"native").exists()
              and not (folder/"requests").exists(), "Cannot add an intervention after evaluation starts")
        study.panel.create(target,design)
    check(spec["code"] == study.versions() and read(target) == design, "Changed auxiliary registration")
    return design


def compare(controls: dict, active: dict) -> dict:
    results = {}
    for name in BASE:
        x = controls[name]
        first,peak,_ = replay.difference(x,active)
        delta = x["success"].astype(int)-active["success"].astype(int)
        check(np.all((first==0)|(first>=6)), "Readout changed the first action block")
        results[name] = dict(net=delta.tolist(),changed=int((first>0).sum()),
                             large=int((peak>1.e-4).sum()),above_zero=int((delta>0).sum()),
                             below_zero=int((delta<0).sum()))
    return results


def summarize(records: dict, spec: dict) -> dict:
    weights,draws = spec["weights"],spec["draws"]
    n = spec["n"]
    sources = np.array([e for d in draws for e,_ in spec["inputs"][str(d)]["starts"]])
    check(set(records)=={f"s{w}-e{d}" for w in weights for d in draws}, "Wrong supplemental coverage")
    output = {}
    for name in BASE:
        terms = [records[f"s{w}-e{d}"]["effects"][name] for w in weights for d in draws]
        net = np.array([r["net"] for r in terms])
        check(net.shape == (len(weights)*len(draws),n) and np.isin(net,[-1,0,1]).all(), "Unpaired sources")
        relative = net.reshape(len(weights),-1)
        result = {k:sum(t[k] for t in terms) for k in ("changed","large","above_zero","below_zero")}
        check(result["above_zero"]-result["below_zero"] == int(relative.sum()), "Net mismatch")
        if spec["group"] != "pilot":
            result["contrast"] = audit.clustered(relative,sources)
        output[name] = result
    return dict(successes=sum(r["successes"] for r in records.values()),reference_minus_current=output)


def submit(group: str, folder: Path, lock: str, workers: int, verify: bool) -> None:
    gpu = e1.bind_gpu()
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    spec = study.bind(folder,group,lock)
    original = read(folder/"receipts.json")
    code = bind(folder,lock,False)
    path = folder/"receipts.json"
    hashed = e1.sha256_file(path)
    check(original["selection"] == lock and gpu == spec["runtime"]["gpu"] and 1<=workers<=12,
          "Invalid native reference")
    branch = study.forecast.VARIANTS[NAME]
    check(branch.trained == study.PRIMARY and branch.intervention == "current", "Changed ablation")
    receipts, _, _ = study.forecast.training()
    _, processor = study.forecast.tokens.preprocess()
    records = {}
    with h5py.File(study.clips.SOURCE,"r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        scaler = study.normalization(archive,spec)
        stats = np.stack([scaler.mean_,scaler.scale_])
        for w in spec["weights"]:
            model = fit.checkpoint(w,receipts["weights"][str(w)])
            net = fit.restore(w,branch.trained,read(study.clips.OUT/"fit"/f"{w}-{branch.trained}.json"))
            signatures = [fit.hashes(m) for m in (model,net)]
            def solve(rgb,goal,past):
                return physical.solve(model,net,branch,processor,scaler,rgb,goal,past)
            for d in spec["draws"]:
                key = f"s{w}-e{d}"
                ref = original["cells"][key]
                starts = spec["inputs"][str(d)]["starts"]
                check(starts == ref["origins"] and np.array_equal(stats,ref["scale"]), "Misaligned origins")
                src = physical.camera.inputs(archive,starts)
                check(digest(src[-1]) == spec["inputs"][str(d)]["initial_history_sha256"], "Wrong history")
                receipt,x = physical.fork(solve,src,d,stats,pool)
                controls = {k:fit.retrieve(study.cache(folder,key,k),ref["arms"][k]["arrays"]) for k in BASE}
                study.validate_execution(NAME,x,receipt,controls,ref["arms"])
                errors = replay.replay(model,net,branch,replay.reconstruct(archive,starts),receipt,x,
                                       processor,scaler,d,pool)
                records[key] = dict(receipt=receipt, arrays=fit.retain(study.cache(folder,key,NAME),x,verify),
                                    effects=compare(controls,x),successes=int(x["success"].sum()),
                                    errors=digest(errors))
                check(signatures == [fit.hashes(m) for m in (model,net)], "Modified networks")
                print("Replayed isolated readout",group,key,flush=True)
            del model,net
            gc.collect()
            torch.cuda.empty_cache()
    check(code == bind(folder,lock,False) and hashed == e1.sha256_file(path), "Configuration drift")
    study.clips.save(folder/"current.json",dict(code=code,prior=hashed,cells=records,
                                                summary=summarize(records,spec)),verify)
    print("Verified isolated readout",group,len(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=study.GROUPS)
    parser.add_argument("--pilot",type=Path)
    parser.add_argument("--selection",required=True)
    parser.add_argument("--workers",type=int,default=6)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze",action="store_true")
    mode.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    folder = study.directory(args.group,args.pilot)
    if args.freeze:
        bind(folder,args.selection,True)
        print("Registered auxiliary",e1.sha256_file(folder/"auxiliary.json"))
    else:
        submit(args.group,folder,args.selection,args.workers,args.verify)
