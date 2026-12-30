"""Repeat the locked local response correction on previously scored PushT start lists."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_contact_feedback as dev
from experiments import mqr_jepa_joint_repeat as parent

base, fit, fb, sha = dev.base, dev.fit, dev.fb, dev.sha
OUT, CACHE = dev.OUT/"repeat", dev.CACHE/"repeat"
ORIGINAL = {
    "design": "f4637a2a6b06c8d991322f8bec6f8b5022f742ceb9cf4bf22e1fb149f3b16573",
    "native": "108b5eea7c6b7ae4b7791130baf77a530a21fd002568e1333d5c616a93239db1",
    "world": "bbf2f066ca436092d7574966d081ac13fe294cb82406101919a9f7c2b0950f2f",
    "outcomes": "1f3d86b3effcab874b7cc94c97ff3311d8be4638bb61599506f2e034a6850f23",
}
PILOT_SOURCE = "7ca3c9aafc40c95fc67e50c4309a42759d305f71c921684d2139cff8e2fee8ba"
GROUPS = ("published", "novel")
FAMILY = (("frozen","late"), *(("feedback", k) for k in
          ("frozen","late","direct","target","constant","first_swap","key_swap","reset","last",
           "plane","sum","gru","no_dream")))


def roots(pilot: int) -> tuple[Path, Path]:
    check(type(pilot) is int and pilot >= 0, "Wrong repeat")
    tmp = CACHE/f"pilot{pilot}"
    return (tmp,tmp/"native") if pilot else (OUT,CACHE/"native")


def grid(pilot: int) -> dict:
    if pilot:
        return {k:dict(group="pilot", weight=m["weight"], draw=m["draw"]) for k,m in dev.selected(1).items()}
    files = read(parent.OUT/"native.json")
    check(files["selection"] == ORIGINAL["design"], "Different deployment")
    result = {}
    for g in GROUPS:
        spec,_ = parent.old.audited(g)
        for w in TRAIN:
            for d in spec["draws"]:
                key = g+"/"+parent.old.name(w,d)
                path = parent.OUT/(key+".json")
                check(sha(path)==files["files"][key] and read(path)["origins"]==spec["inputs"][str(d)]["starts"],
                      "Wrong source")
                result[key] = dict(group=g, weight=w, draw=d)
    check(set(result) == set(files["files"]) and len(result) == 81, "Wrong public or supplementary grid")
    return result


def design(pilot: int) -> dict:
    for key, s in ORIGINAL.items():
        path = parent.OUT/(key+".json")
        check(sha(path)==s and (key=="design" or read(path.with_suffix(".verified.json"))==dict(record=s)),
              "Unverified historical control")
    check(sha(dev.OUT/"outcomes.json")==PILOT_SOURCE and read(dev.OUT/"outcomes.verified.json")==
          dict(record=PILOT_SOURCE) and dev.design(0)==read(dev.OUT/"design.json"), "Unverified development")
    parent.bind(ORIGINAL["design"])
    files = (Path(__file__), Path(parent.__file__), ROOT/"analysis/mqr_jepa_feedback_repeat.py",
             ROOT/"test_mqr_jepa_feedback_repeat.py", ROOT/"analysis/mqr_jepa_feedback_repeat_protocol.md",
             ROOT/"analysis/mqr_jepa_contact_repeat.py", ROOT/"analysis/mqr_jepa_predictor_confirmation.py",
             ROOT/"analysis/mqr_jepa_contact_feedback_results.md", parent.contact.OUT/"receipts.json")
    return dict(parent=ORIGINAL, development=PILOT_SOURCE, pilot=pilot, gpu=dev.TRAIN_DEVICE,
                development_spec=sha(dev.OUT/"design.json"), arms=list(fb.ARMS), runtime=parent.panel.environment(),
                family=[list(pair) for pair in FAMILY], batches=grid(pilot),
                code={str(p.relative_to(ROOT)):sha(p) for p in files})


def origin(key: str, meta: dict) -> tuple:
    """Read signed visual and command tensors. Do not unpack response or outcome arrays."""
    if meta["group"] == "pilot":
        return (*dev.receipt(key), dev.joint.CACHE/"native"/key)
    check(meta["group"] in GROUPS and key==meta["group"]+"/"+parent.old.name(meta["weight"],meta["draw"]),
          "Unregistered source")
    path = parent.OUT/(key+".json")
    check(sha(path)==read(parent.OUT/"native.json")["files"][key], "Changed physical prefix")
    prior = read(path)
    location = parent.CACHE/"native"/key
    earlier = parent.contact.OUT/(key+".json")
    link = read(parent.contact.OUT/"receipts.json")
    check(link["selection"]==parent.PARENTS[1] and sha(earlier)==link["cells"][meta["group"]][key.split("/")[1]],
          "Unverified visual input")
    original = read(earlier)
    check(all(original[k]==prior[k] for k in ("origins","weight","draw","scale","limit")) and
          original["call"]==prior["prefixes"]["joint"]["calls"][0], "Changed visual coordinates")
    inputs = dev.public_fields(parent.contact.CACHE/key/"initial.npz", original["first"], dev.FIELDS)
    first = dev.public_fields(location/"decision.npz", prior["decision"], ("motor_joint",))["motor_joint"]
    check(original["call"]["plan"]==digest(inputs["commands"]) and first.shape==(100,25,2),
          "Wrong proposal")
    return prior, inputs, first, np.asarray(prior["scale"]), prior["limit"], location


def stage(root: Path, cache: Path, key: str, name: str, row: dict, fields: dict, verify: bool) -> None:
    row[name] = fit.retain(cache/key/(name+".npz"),fields,verify)
    path = root/name/(key+".json")
    dev.save(path,row,verify)
    row["commit" if name=="first" else "decision"] = sha(path)


def submit(model, nets, archive, pool, key: str, meta: dict, root: Path, cache: Path, verify: bool) -> str:
    prior, x, first, stats, unit, place = origin(key,meta)
    starts = prior["origins"]
    source = dev.joint.restricted.selected(archive,starts)
    rgb,goal,private,history = base.physical.camera.inputs(source,starts)
    prefix = prior["prefixes"]["joint"]
    before,after = prefix["calls"]
    check(all(digest(v)==before[k] for k,v in (("rgb",rgb),("goal",goal),("issued",history)))
          and float(np.sqrt((stats[1]**2).mean())) == unit, "Unexpected history")
    actor = dev.fitted.old.response()
    memory,left = dev.anticipate(model,nets,x,history,first,stats,actor)
    record = dict(origins=starts)
    stage(root,cache,key,"first",record,left,verify)

    state,slots,path = base.active(private,meta["draw"],first,pool)
    live = np.stack([state[i][3] for i in slots])
    past = first[slots,-5:].copy()
    check(len(slots)>0 and digest(path)==prefix["after"]["prefix"]
          and all(digest(v)==after[k] for k,v in (("rgb",live),("goal",goal[slots]),("issued",past))),
          "Different arrived camera or history")
    current = dev.public_fields(place/"after_joint.npz",prefix["after"],(*dev.FIELDS,"slots"))
    check(np.array_equal(current.pop("slots"),slots) and after["plan"]==digest(current["commands"]),
          "Missing or extra second solve")
    plans,right = dev.update(model,nets,memory,x["cls_late"],current,slots,past,stats,unit,actor)
    stage(root,cache,key,"second",record,right,verify)
    record["arms"] = {}
    for name in fb.ARMS:
        value = base.observer.continue_from(private,meta["draw"],first,plans[name],state,slots,pool)
        record["arms"][name] = fit.retain(cache/key/(name+".npz"),value,verify)
    check(record["arms"]["late"]==prior["arms"]["joint"] and record["arms"]["nominal"]==prior["arms"]["joint_only"],
          "Earlier joint controller changed")
    if meta["group"]=="pilot":
        check(record==read(dev.OUT/"cells"/(key+".json")), "Old development case changed")
    file = root/"cells"/(key+".json")
    dev.save(file,record,verify)
    print("Submitted response repeat",key,flush=True)
    return sha(file)


def visit(args, cfg: dict, production: bool, callback) -> dict:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    result = {}
    with sdpa_kernel_context("math"), h5py.File(dev.joint.clips.SOURCE,"r",swmr=True) as archive, \
            ProcessPoolExecutor(args.workers,mp_context=get_context("spawn")) as pool:
        for w in sorted({m["weight"] for m in cfg["batches"].values()}):
            model,nets = dev.networks(w,production)
            before = fit.hashes(model)
            for key,meta in cfg["batches"].items():
                if meta["weight"]==w:
                    result[key] = callback(model,nets,archive,pool,key,meta)
            check(not torch.cuda.is_initialized() and before==fit.hashes(model), "Modified frozen world")
    check(result.keys()==cfg["batches"].keys() and design(args.pilot)==cfg,"Input drift")
    return result


def collect(args) -> None:
    root, cache = roots(args.pilot)
    cfg = design(args.pilot)
    dev.save(root/"design.json",cfg,args.verify)
    cells = visit(args,cfg,True,lambda *x:submit(*x,root,cache,args.verify))
    dev.seal(root/"receipts.json",dict(design=sha(root/"design.json"),cells=cells),args.verify)
    print("Verified response repeat",len(cells),len(fb.ARMS),flush=True)


if __name__=="__main__":
    collect(dev.options())
