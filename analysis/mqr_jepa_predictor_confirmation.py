"""Replay all issued actions and first hits and compare the ring to predeclared controls."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_predictor_control as replay
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_predictor_published as released
from experiments import mqr_jepa_predictor_confirmation as study

e1, physical, fit = study.e1, study.physical, study.fit
PRIMARY, ARMS = study.PRIMARY, study.ARMS


def assess_cell(folder: Path, spec: dict, selection: str, key: str, cell: dict, model, nets: dict,
                scaler, processor, archive, pool) -> tuple:
    w, draw = cell["weight"], cell["draw"]
    starts = spec["inputs"][str(draw)]["starts"]
    check(key == f"s{w}-e{draw}" and cell["origins"] == starts and set(cell["arms"]) == set(ARMS)
          and np.array_equal(cell["scale"],np.stack([scaler.mean_,scaler.scale_])), "Unpaired cell")
    initial = replay.reconstruct(archive,starts)
    check(digest(initial[-1]) == spec["inputs"][str(draw)]["initial_history_sha256"], "History mismatch")
    actions, errors, matched = {}, {}, {}
    for name in ARMS:
        item = cell["arms"][name]
        check(item == read(folder/"native"/key/(name+".json")), "Changed action submission")
        values = fit.retrieve(study.cache(folder,key,name),item["arrays"])
        receipt = item["receipt"]
        study.validate_execution(name,values,receipt,actions,cell["arms"])
        branch = study.forecast.VARIANTS[name]
        errors[name] = replay.replay(model,nets[branch.trained],branch,initial,receipt,values,
                                     processor,scaler,draw,pool)
        if spec["world"] and name in ("frozen",PRIMARY):
            mode = "direct" if name == "frozen" else name
            row = released.validate(folder,spec,selection,w,draw,mode)
            # The same schedule, input transforms, issued prefix and earliest success.
            physical.check_baseline(row,receipt,values)
            if name == PRIMARY:
                check([v["latent"] for v in receipt["calls"]] ==
                      [v["prediction"] for v in row["trace"]["plans"]], "Changed World forecasts")
            matched[mode] = e1.sha256_file(folder/released.filename(spec,w,draw,mode))
        actions[name] = values
    return replay.rows(actions,errors,cell,starts), matched


def clustered(rows: np.ndarray, source: np.ndarray, seed: int = 38177) -> dict:
    """Paired effects [weight, occurrence] with synchronized whole-episode resampling."""
    x = np.asarray(rows,dtype=float)
    if (x.ndim != 2 or x.shape[0] != 3 or not x.shape[1] or source.shape != (x.shape[1],)
            or not np.isfinite(x).all()):
        raise ValueError("Expected three complete training weights on common source positions")
    ids, inv, counts = np.unique(source,return_inverse=True,return_counts=True)
    by_source = np.bincount(inv,weights=x.mean(0))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(40):
        sample = rng.integers(len(ids),size=(250,len(ids)))
        numerator = by_source[sample].sum(1)
        denominator = counts[sample].sum(1)
        draws.append(numerator/denominator)
    scores = x.sum(1)
    signs = np.array(list(product((-1,1),repeat=3)))
    return dict(origins=len(ids), occurrences=x.shape[1], mean=float(x.mean()),
                source_mean=float(np.mean(by_source/counts)), net=scores.tolist(),
                interval=np.quantile(np.concatenate(draws),[.025,.975]).tolist(),
                p=float((abs(signs@scores) >= abs(scores.sum())-1.e-12).mean()))


def holm(probabilities: dict) -> dict:
    names = sorted(probabilities,key=probabilities.get)
    sequence = [probabilities[k] for k in names]
    if not sequence or any(not 0. <= p <= 1. for p in sequence):
        raise ValueError("Incomplete family")
    adjusted = np.minimum(1.,np.maximum.accumulate(np.arange(len(names),0,-1)*sequence))
    return dict(zip(names,adjusted.tolist(),strict=True))


def verify_grid(rows: list, spec: dict) -> list:
    """No hidden omissions, duplicated slots, shifted starts or weights."""
    ordered = sorted(rows,key=lambda r:(r["weight"],r["draw"],r["slot"]))
    alignment = [(r["weight"],r["draw"],r["slot"],r["source"],r["start"]) for r in ordered]
    expected = [(w,d,j,e,t) for w,d in product(sorted(spec["weights"]),sorted(spec["draws"]))
                for j,(e,t) in enumerate(spec["inputs"][str(d)]["starts"])]
    check(alignment == expected and len(alignment) == len(spec["weights"])*len(spec["draws"])*spec["n"]
          and all(set(x["arms"]) == set(ARMS) for x in rows), "Incomplete confirmation panel")
    return ordered


def score(rows: list, spec: dict) -> dict:
    ordered = verify_grid(rows,spec)
    if spec["group"] == "pilot":
        return dict(count=len(ordered))
    n = len(ordered)//3
    source = np.asarray([r["source"] for r in ordered[:n]])
    check(len(set(source)) == spec["origins"] and (spec["group"] != "novel" or n == len(set(source)) == 2400),
          "Incorrect source set")
    reference = {}
    for key in ("frozen",PRIMARY):
        arm = reference[key] = {}
        for name in ARMS:
            a,b = ([r["arms"][m] for r in ordered] for m in (name,key))
            delta = np.array([x["success"]-y["success"] for x,y in zip(a,b,strict=True)]).reshape(3,n)
            first = np.array([x["first" if key == "frozen" else "first_to_primary"] for x in a])
            check(all((t > 0) == (x["issued"] != y["issued"]) for x,y,t in zip(a,b,first,strict=True)),
                  "Spurious action difference")
            stops = np.array([x["stop"] for x in a])
            wins = np.array([x["success"] for x in a]).reshape(3,n)
            draw = delta.reshape(3,-1,spec["n"]).sum(2)
            arm[name] = dict(successes=int(wins.sum()),by_weight=wins.sum(1).tolist(),
                             rescued=int((delta > 0).sum()), harmed=int((delta < 0).sum()),
                             stops=int(stops.sum()), replan=int((stops > 25).sum()),
                             early=int(((stops <= 25) & (wins.ravel() == 1)).sum()),
                             first={str(j):int((first == j).sum()) for j in np.unique(first)},
                             changed=int((first>0).sum()), by_draw=draw.tolist(), contrast=clustered(delta,source))
            if spec["group"] == "novel":
                arm[name]["halves"] = [int(x.sum()) for x in np.split(delta,2,axis=1)]
    base = reference["frozen"][PRIMARY]
    contrasts = {k:r["contrast"]["p"] for k,r in reference[PRIMARY].items()
                 if k not in ("frozen",PRIMARY,"multi_ring_off")}
    check(len(contrasts) == 6 and reference["frozen"]["multi_ring_off"]["changed"] == 0, "Changed family")
    passed = (base["contrast"]["interval"][0] > 0. and min(base["contrast"]["net"]) > 0.
              and min(base.get("halves",[0])) > 0 and base["contrast"]["mean"] > 0.)
    return dict(comparisons=reference, structural_holm=holm(contrasts),
                consistent=bool(passed) if spec["group"] == "novel" else None)


def audit(folder: Path, group: str, selection: str, workers: int, verify: bool) -> None:
    gpu = e1.bind_gpu()
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    spec = study.bind(folder,group,selection)
    receipts, _, _ = study.forecast.training()
    inputs = folder/"receipts.json"
    signature = e1.sha256_file(inputs)
    original = read(inputs)
    expected = {f"s{w}-e{d}" for w,d in product(spec["weights"],spec["draws"])}
    check(1 <= workers <= 12 and gpu == spec["runtime"]["gpu"] and original["selection"] == selection
          and set(original["cells"]) == expected, "Incomplete cell list or GPU mismatch")
    files = {released.filename(spec,w,d,a) for w,d,a in product(spec["weights"],spec["draws"],spec["world"])}
    check({p.name for p in folder.glob("*-pusht-s*-e*-*.json")} == files, "Different World run list")
    _, processor = study.forecast.tokens.preprocess()
    rows, world = [], {}
    with h5py.File(study.clips.SOURCE,"r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        scaler = study.normalization(archive,spec)
        for w in spec["weights"]:
            model = fit.checkpoint(w,receipts["weights"][str(w)])
            nets = study.forecast.networks(w)
            signatures = [fit.hashes(m) for m in (model,*nets.values())]
            for draw in spec["draws"]:
                key = f"s{w}-e{draw}"
                outcomes, world[key] = assess_cell(folder,spec,selection,key,original["cells"][key],
                                                   model,nets,scaler,processor,archive,pool)
                rows.extend(outcomes)
                check(signatures == [fit.hashes(m) for m in (model,*nets.values())], "Model update in replay")
                print("Checked confirmation",group,key,flush=True)
            del model,nets
            gc.collect()
            torch.cuda.empty_cache()
    check(spec == study.bind(folder,group,selection) and signature == e1.sha256_file(inputs),
          "Changed configuration or outcome ledger")
    summary = score(rows,spec)
    study.clips.save(folder/"scores.json",dict(selection=selection,receipts=signature,world=world,
                                                summary=summary,rows=rows),verify)
    print("Verified confirmation",group,len(rows),len(ARMS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=study.GROUPS)
    parser.add_argument("--pilot",type=Path)
    parser.add_argument("--selection",required=True)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    audit(study.directory(args.group,args.pilot),args.group,args.selection,args.workers,args.verify)
