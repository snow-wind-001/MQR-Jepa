"""Repeat only the second-plan correction on already evaluated INTACT PushT panels."""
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
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, EVAL, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_patch_control as base
from experiments import mqr_jepa_predictor_confirmation as prior

panel, fit, clips, e1, sha = prior.panel, base.fit, base.clips, base.e1, base.sha
physical, observer, scene = base.physical, base.observer, base.scene
OUT, CACHE = base.motion.OUT/"replan", base.motion.CACHE/"replan"
PRIMARY = "late_second"
METHODS = dict(frozen="off", bypass="off", late_second="late", early_second="early",
               random_second="random", late_sum="sum", late_reverse="reverse", fixed_joint="joint")
PARENTS = {
    "published": "b8510f15e20569de4f6f3a9e0523a66d17dcb8721db77a265e2287c8108d7d56",
    "novel": "c772f9b6edf45709eb575024b0c5c6c89f028673aa6bbca332193decfd0dda0a",
}
PROTOCOL = ROOT/"analysis/mqr_jepa_patch_replan_protocol.md"


def name(w: int, draw: int) -> str:
    return f"s{w}-e{draw}"


def audited(group: str) -> tuple[dict, dict]:
    """Use only two existing manifests and the prior action statistics. No resampling."""
    check(group in PARENTS, "Only previously used evaluations are allowed")
    folder = prior.directory(group)
    spec = panel.selection(folder, PARENTS[group])["design"]
    book = read(folder/"receipts.json")
    draws = list(EVAL if group == "published" else prior.DRAWS)
    check(spec["group"] == group and spec["weights"] == list(TRAIN) and spec["n"] == 100
          and spec["draws"] == draws and spec["runtime"] == panel.environment()
          and set(spec["inputs"]) == set(map(str, draws)) and book["selection"] == PARENTS[group]
          and set(book["cells"]) == {name(w,d) for w in TRAIN for d in draws},
          "Wrong historical evaluation")
    stats = set()
    for w in TRAIN:
        for draw in draws:
            fact = spec["inputs"][str(draw)]
            r = book["cells"][name(w,draw)]
            check((r["weight"],r["draw"]) == (w,draw) and r["origins"] == fact["starts"]
                  and len(r["origins"]) == 100 and digest(np.asarray(r["scale"])) == fact["action_statistics_sha256"],
                  "Pairing or cached normalization changed")
            stats.add(fact["action_statistics_sha256"])
            if group == "published":
                file = prior.public_name(w,draw)
                check(sha(prior.E1/file) == spec["original"][file], "Changed public Direct")
    ids = {e for d in draws for e,_ in spec["inputs"][str(d)]["starts"]}
    check(len(ids) == spec["origins"] == (299 if group == "published" else 2400)
          and len(stats) == 1, "Wrong source counts or normalization")
    return spec, book["cells"]


def design() -> dict:
    files = [PROTOCOL, Path(__file__), Path(prior.__file__), Path(base.__file__),
             ROOT/"experiments/mqr_jepa_patch_world.py", ROOT/"analysis/mqr_jepa_patch_replan.py",
             ROOT/"test_mqr_jepa_patch_replan.py", ROOT/"test_mqr_jepa_patch_world.py",
             ROOT/"analysis/mqr_jepa_predictor_confirmation.py", ROOT/"analysis/mqr_jepa_predictor_source_signs.py",
             ROOT/"analysis/mqr_jepa_patch_motion_protocol.md", ROOT/"analysis/mqr_jepa_patch_control_results.md",
             base.OUT/"paired_observer.json", base.OUT/"outcomes.json"]
    shared = base.design(observer.frames.groups(), panel.environment()["gpu"])
    used = {int(s[0]) for s in read(clips.OUT/"clips.json")["windows"]}
    check(len(used) == 4852, "Missing fit partition")
    for group in PARENTS:
        spec, _ = audited(group)
        files.extend(prior.directory(group)/k for k in ("design.json","receipts.json","scores.json"))
        ids = {e for r in spec["inputs"].values() for e,_ in r["starts"]}
        check(used.isdisjoint(ids), "Reused source in post-training")
        used.update(ids)
    return dict(parents=PARENTS, methods=METHODS, primary=PRIMARY, world=["frozen", PRIMARY],
                precision=shared["precision"], stages=list(base.rp.STAGES),
                code={**shared["code"], **{str(f.relative_to(ROOT)):sha(f) for f in files}})


def bind(selection: str) -> dict:
    lock = panel.selection(OUT, selection)
    check(lock["design"] == design() and panel.sources() == lock["code"]
          and panel.environment() == lock["runtime"], "Inputs, software or protocol changed")
    return lock["design"]


def development() -> tuple:
    """Before locking, use only an already scored 100-slot development batch."""
    table = observer.frames.groups()
    k,m = next((k,m) for k,m in sorted(table.items()) if m["panel"] in physical.PANELS and m["weight"] == TRAIN[0])
    row = physical.baseline(k,m)
    w, draw = m["weight"], m["draw"]
    scale = observer.cached.scaling(None,table)[m["panel"]]
    stat = np.stack([scale.mean_, scale.scale_])
    fact = {k:row["trace"][k] for k in ("initial_history_sha256","action_statistics_sha256")}
    fact["starts"] = row["starts"]
    spec = dict(group="pilot", weights=[w], draws=[draw], inputs={str(draw):fact},
                checkpoints={str(w):row["checkpoint"]["sha256"]}, n=len(row["starts"]))
    check(spec["n"] == 100, "Wrong pilot length")
    return spec, {name(w,draw):dict(scale=stat.tolist(), reference=row)}


def scaler(fact: dict, cell: dict):
    return observer.cached.restore(np.asarray(cell["scale"]), fact["action_statistics_sha256"])


def check_calls(calls: list, old: list) -> None:
    check(len(calls) == len(old) and all(
        raw["issued"] == before["preceding"] and all(raw[k] == before[k]
        for k in ("rgb","goal","inputs","calls","plan")) for raw,before in zip(calls,old)),
        "Nominal plans, observations, live slots or module calls changed")


def check_direct(group: str, w: int, draw: int, reference: dict, calls: list,
                 first: dict, second: dict, arm: dict) -> None:
    """Compare fresh outputs only after execution. Archived plans never feed control."""
    plans = second.get("commands", np.empty((0,5,10),dtype=np.float32))
    arrays = dict(first=first["commands"], second=plans, slots=second["slots"], prefix=second["prefix"],
                  **{k:arm[k] for k in ("stops","success","sent","final")})
    if group == "pilot":
        physical.check_baseline(reference["reference"], dict(calls=calls), arrays)
        return
    signed = reference["arms"]["frozen"]
    check_calls(calls,signed["receipt"]["calls"])
    check({k:digest(a) for k,a in arrays.items()} == signed["arrays"], "Changed Direct replay")
    if group == "published":
        physical.check_baseline(read(prior.E1/prior.public_name(w,draw)),dict(calls=calls),arrays)

def cell(model, processor, nets: base.Models, archive, pool, w: int, draw: int, spec: dict,
         old: dict, verify: bool) -> dict:
    """Solve the first plan once, and branch only after a live t25 measurement."""
    group, key = spec["group"], name(w,draw)
    fact = spec["inputs"][str(draw)]
    scale = scaler(fact, old)
    stats = np.stack([scale.mean_,scale.scale_])
    limit = float(np.sqrt(np.square(stats[1]).mean()))
    x,goal,private,history = physical.camera.inputs(archive,fact["starts"])
    check(digest(history) == fact["initial_history_sha256"], "Different pre-start commands")
    first,call = observer.direct(model,processor,scale,x,goal,history)
    issued = inverse_transform(first["commands"],stats)
    stage,slots,prefix = base.active(private,draw,issued,pool)
    after = dict(prefix=prefix,slots=slots)
    calls = [call]
    if len(slots):
        live = np.stack([stage[i][3] for i in slots])
        past = issued[slots,-5:].copy()
        current,replan = scene.observe(model,processor,scale,live,goal[slots],past,nets.readers,base.rp.STAGES)
        calls.append(replan)
        after.update(current)
        nominal = inverse_transform(after["commands"],stats)

    def store(tag: str, values: dict) -> dict:
        if group == "pilot":
            return {k:digest(v) for k,v in values.items()}
        return fit.retain(CACHE/group/key/(tag+".npz"),values,verify)

    record = dict(weight=w,draw=draw,origins=fact["starts"],limit=limit,scale=stats.tolist(),
                  calls=calls,first=store("initial",first),second=store("after",after),arms={})
    for arm,mode in METHODS.items():
        plan = (base.commands(nets,after,past,nominal,mode,limit,fit.DEVICE)
                if len(slots) else np.empty_like(issued[:0]))
        out = observer.continue_from(private,draw,issued,plan,stage,slots,pool)
        if mode == "off":
            check_direct(group,w,draw,old,calls,first,after,out)
        record["arms"][arm] = store(arm,out)
    check(record["arms"]["frozen"] == record["arms"]["bypass"], "Bypass changed the rollout")
    return record


@torch.inference_mode()
def run(selection: str, workers: int, verify: bool, pilot: bool) -> None:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    cv2.setNumThreads(1)
    gpu = e1.bind_gpu()
    check(1 <= workers <= 8 and not (pilot and (selection or verify)), "Unexpected mode")
    if not pilot:
        bind(selection)
    _,_,inventory = observer.study.inputs()
    _,processor = fit.tokens.preprocess()
    receipts = {}
    with h5py.File(clips.SOURCE,"r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        for group in (("pilot",) if pilot else PARENTS):
            spec,book = development() if pilot else audited(group)
            entries = receipts[group] = {}
            for w in spec["weights"]:
                trained = inventory["weights"][str(w)]
                check(spec["checkpoints"][str(w)] == trained["weights"], "Changed checkpoint")
                model = fit.checkpoint(w,trained)
                nets = base.networks(w,gpu)
                frozen = base.fingerprints(model,nets)
                for d in spec["draws"]:
                    key = name(w,d)
                    values = cell(model,processor,nets,archive,pool,w,d,spec,book[key],verify)
                    if not pilot:
                        path = OUT/group/(key+".json")
                        clips.save(path,values,verify)
                        entries[key] = sha(path)
                    print("Checked shared Direct prefix",group,key,len(METHODS),flush=True)
                check(frozen == base.fingerprints(model,nets), "Changed parameters during deployment")
                del model,nets
                gc.collect()
                torch.cuda.empty_cache()
    if not pilot:
        bind(selection)
        clips.save(OUT/"receipts.json", dict(selection=selection,cells=receipts),verify)
    print("Verified replanning pilot" if pilot else "Verified replanning panels",
          sum(len(g) for g in receipts.values()),len(METHODS),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--selection", default="")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--pilot", action="store_true")
    group.add_argument("--freeze", action="store_true")
    args = cli.parse_args()
    if args.freeze:
        panel.make_lock(OUT,design(),"Second-plan correction after observing mixed effects of changing both plans.")
        print(sha(OUT/"design.json"))
    else:
        run(args.selection,args.workers,args.verify,args.pilot)
