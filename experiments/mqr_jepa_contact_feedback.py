"""Replay only the approved development prefixes, sealing all first-leg predictions before feedback."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_joint_failures as known
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_innovation_tokens as paths
from experiments import mqr_jepa_state_fit as fitted
from mqr.jepa import contact_feedback as fb

joint = known.joint
base,fit,sha,save = joint.base,joint.fit,joint.sha,joint.clips.save
OUT,CACHE = joint.OUT/"feedback",joint.CACHE/"feedback"
WEIGHTS = "55eea5f8dd15128b01de455c8643b17103b8bc2582bb5eac66a68a45639dee08"
TRAIN_DEVICE = "GPU-3b9719c1-ad76-ae00-6054-83839ccd56fd"
FIELDS = ("start","commands","cls_late","goal_cls_late")
tensor = torch.from_numpy


def roots(pilot: int) -> tuple[Path,Path]:
    temp = CACHE/f"pilot{pilot}"
    return (temp,temp) if pilot else (OUT,CACHE/"native")


def selected(pilot: int) -> dict:
    old = read(joint.OUT/"receipts.json")
    table = base.observer.frames.groups()
    chosen = {k:table[k] for w in TRAIN for k in sorted(old["cells"]) if table[k]["weight"]==w}
    check(len(chosen)==len(old["cells"])==36 and
          all(x["panel"] in base.physical.PANELS for x in chosen.values()),"Unexpected panel")
    return dict(list(chosen.items())[:1]) if pilot else chosen


def design(pilot: int) -> dict:
    old = joint.OUT/"receipts.json"
    for file,expected in ((old,known.ISSUED),(joint.OUT/"outcomes.json",known.PARENT)):
        check(sha(file)==expected and read(file.with_suffix(".verified.json"))==dict(record=expected),
              "Changed development parent")
    check(sha(fitted.OUT/"training.json")==WEIGHTS and
          read(old)["design"]==sha(joint.OUT/"design.json"),"Different evaluated source")
    training = fitted.records(TRAIN_DEVICE)
    scripts = (Path(__file__),Path(fb.__file__),Path(fb.cp.__file__),Path(fb.od.__file__),
               Path(fitted.sr.__file__),Path(fitted.__file__),Path(known.__file__),Path(joint.__file__),
               Path(base.__file__),Path(fit.__file__),Path(paths.__file__),Path(base.observer.__file__),
               Path(base.physical.__file__),Path(joint.restricted.__file__),Path(fit.e1.__file__),
               ROOT/"analysis/mqr_jepa_contact_feedback_protocol.md", ROOT/"analysis/mqr_jepa_contact_feedback.py",
               ROOT/"analysis/mqr_jepa_feedback_reference.py",ROOT/"analysis/mqr_jepa_predictor_control.py",
               ROOT/"analysis/mqr_jepa_patch_control.py",ROOT/"analysis/mqr_jepa_state_reference.py",
               ROOT/"analysis/mqr_jepa_object_reference.py",ROOT/"analysis/mqr_jepa_observer_reference.py",
               ROOT/"analysis/mqr_jepa_region_union.py",ROOT/"test_mqr_jepa_contact_feedback.py",
               ROOT/"analysis/mqr_jepa_predictor_source_signs.py",ROOT/"analysis/mqr_jepa_predictor_content.py",
               ROOT/"analysis/mqr_jepa_predictor_confirmation.py",fit.tokens.OUT,
               base.motion.OUT/"fit.json",base.motion.rgb.OUT/"design.json")
    return dict(code={str(p.relative_to(ROOT)):sha(p) for p in scripts},
                upstream=fit.e1.runtime_hashes(),device="cpu",training_gpu=training["gpu"],
                pilot=pilot,parent=known.ISSUED,prior_outcomes=known.PARENT,models=WEIGHTS,
                torch=str(torch.__version__),arms=list(fb.ARMS),primary="feedback",family=list(fb.MAIN),
                methods={k:asdict(v) for k,v in fb.METHODS.items()},
                panels={k:[d["panel"],d["weight"],d["draw"]] for k,d in selected(pilot).items()})


def public_fields(path: Path, signatures: dict, keys: tuple) -> dict:
    """Read named arrays only. Never unpack simulator states or native outcomes in the controller."""
    with np.load(path,allow_pickle=False) as f:
        arrays = {k:f[k] for k in keys}
    check(all(digest(v)==signatures[k] and np.isfinite(v).all() for k,v in arrays.items()),
          "Uncommitted or nonfinite observation")
    return arrays


def receipt(key: str) -> tuple:
    def cell(source):
        file = source.OUT/"cells"/(key+".json")
        check(read(source.OUT/"receipts.json")["cells"][key]==sha(file),"Changed prefix")
        return read(file)
    old = cell(joint)
    obj = cell(joint.object_study)
    check(sha(joint.object_study.OUT/"receipts.json")==joint.SOURCE["contact"]
          and obj["origins"]==old["origins"] and old["prefixes"]["joint"]["calls"][0]==obj["call"],
          "Different source or timestamp")
    issued = public_fields(joint.CACHE/"native"/key/"plans.npz",old["decision"],("motor_joint",))["motor_joint"]
    views = public_fields(joint.object_study.CACHE/key/"initial.npz",obj["first"],FIELDS)
    check(obj["call"]["plan"]==digest(views["commands"]) and issued.shape==(100,25,2),
          "Inconsistent first solver")
    return old,views,issued,np.asarray(obj["scale"]),obj["limit"]


def arrival(key: str, old: dict, rgb: np.ndarray, target: np.ndarray, past: np.ndarray,
            slots: np.ndarray) -> dict:
    second = old["prefixes"]["joint"]
    fields = public_fields(joint.CACHE/"native"/key/"after_joint.npz",second["after"],(*FIELDS,"slots"))
    call = second["calls"][1]
    check(len(slots)>0 and np.array_equal(slots,fields.pop("slots")) and
          all(call[k]==digest(x) for k,x in (("rgb",rgb),("goal",target),("issued",past),
                                              ("plan",fields["commands"]))),"Changed camera or surviving rows")
    return fields


def networks(w: int, submit: bool) -> tuple:
    import stable_worldmodel as swm

    reference = fit.e1.checkpoint(joint.clips.HOME,"pusht",w)
    original = read(fit.tokens.OUT)["weights"][str(w)]["weights"]
    check(sha(joint.clips.HOME/"checkpoints"/reference)==original,"Unexpected checkpoint")
    model = swm.wm.utils.load_pretrained(reference).eval().requires_grad_(False)
    check(next(model.parameters()).device.type=="cpu" and not model.predict_residual and
          model.predictor.pos_embedding.shape[1]==3,"Wrong prediction architecture")
    record = fitted.records(TRAIN_DEVICE)
    nets = {}
    for name in sorted({m.model for m in fb.METHODS.values()}):
        item,values = fitted.parameters(w,name,record)
        if submit:
            net = fitted.build(w,name,item["rms"],"cpu")
            net.load_state_dict({k:tensor(v) for k,v in values.items()})
            check(fit.hashes(net)==item["final"],"Changed contact head")
            nets[name] = net.double().requires_grad_(False).eval()
        else:
            nets[name] = {k:v.astype(float) for k,v in values.items()}
    return model,nets


@torch.no_grad()
def imagine(model, start: np.ndarray, issued: np.ndarray, scale: np.ndarray) -> tuple:
    actions = issued.copy()
    actions -= scale[0]
    actions /= scale[1]
    x = tensor(start)
    commands = tensor(actions.reshape(len(x),5,10))
    rollout = paths.forecast(model,x,commands)
    return rollout.numpy(),fb.od.increments(x,rollout).double()


def anticipate(model, nets: dict, views: dict, previous: np.ndarray, issued: np.ndarray,
               scale: np.ndarray, motion: fb.od.Motion) -> tuple:
    path,dz = imagine(model,views["start"],issued,scale)
    fields = dict(path=path,issued=issued)
    predictions = {}
    for name,spec in fb.METHODS.items():
        val = fb.anticipate(nets[spec.model],tensor(views["cls_late"]),tensor(previous[:,-1]).double(),
                            tensor(issued).double(),dz,motion,spec)
        predictions[name] = val
        fields.update({name+"_"+k:x.numpy() for k,x in val._asdict().items()})
    return predictions,fields


def update(model, nets: dict, predictions: dict, initial: np.ndarray, actual: dict,
           slots: np.ndarray, prior: np.ndarray, scale: np.ndarray, unit: float,
           motion: fb.od.Motion) -> tuple:
    nominal = joint.inverse_transform(actual["commands"],scale)
    image,goal = (tensor(actual[k]) for k in ("cls_late","goal_cls_late"))
    last = tensor(prior[:,-1]).double()
    offset,visible = base.translate(actual,"late")
    late = motion.revise(last,tensor(nominal).double(),tensor(offset),tensor(visible),unit)[0].float()
    path,dz = imagine(model,actual["start"],late.numpy(),scale)
    plans = dict(nominal=nominal,late=late.numpy())
    fields = dict(**plans,path=path)
    for name,spec in fb.METHODS.items():
        anchor = fb.Anchor(*(v[slots] for v in predictions[name]))
        mem = fb.identify(anchor,tensor(initial[slots]),image,goal,spec.evidence)
        value = fb.revise(nets[spec.model],mem,image,goal,last,tensor(nominal),late,dz,motion,unit,spec)
        plans[name] = value.issue.numpy()
        fields.update({name+"_"+k:x.numpy() for k,x in {**value._asdict(),**mem._asdict()}.items()})
    check(np.array_equal(fields["feedback_shift"],-fields["reverse_shift"]) and
          np.array_equal(fields["feedback_predicted"],fields["detach_query_predicted"]) and
          np.array_equal(fields["feedback_error"],fields["key_swap_error"]) and
          np.array_equal(fields["feedback_key"],fields["pose_swap_key"]),"Coupled interventions")
    return plans,fields


def submit_cell(model,nets,archive,pool,key: str,meta: dict,folder: Path,cache: Path,verify: bool) -> dict:
    old,initial,first,scale,unit = receipt(key)
    view = joint.restricted.selected(archive,old["origins"])
    x,goal,private,history = base.physical.camera.inputs(view,old["origins"])
    calls = old["prefixes"]["joint"]["calls"]
    check((digest(x),digest(goal),digest(history))==tuple(calls[0][k] for k in ("rgb","goal","issued"))
          and np.sqrt(np.mean(scale[1]**2))==unit,"Initial observations or normalizer changed")
    response = fitted.old.response()
    pending,fields = anticipate(model,nets,initial,history,first,scale,response)
    record = dict(origins=old["origins"],first=fit.retain(cache/key/"first.npz",fields,verify))
    p = folder/"first"/(key+".json")
    save(p,record,verify)
    record["commit"] = sha(p)

    stage,slots,prefix = base.active(private,meta["draw"],first,pool)
    check(digest(prefix)==old["prefixes"]["joint"]["after"]["prefix"],"Different fixed prefix")
    past = first[slots,-5:].copy()
    rgb = np.stack([stage[i][3] for i in slots])
    after = arrival(key,old,rgb,goal[slots],past,slots)
    plans,fields = update(model,nets,pending,initial["cls_late"],after,slots,past,scale,unit,response)
    record["second"] = fit.retain(cache/key/"second.npz",fields,verify)
    p = folder/"second"/(key+".json")
    save(p,record,verify)
    record.update(decision=sha(p),arms={})
    for name in fb.ARMS:
        result = base.observer.continue_from(private,meta["draw"],first,plans[name],stage,slots,pool)
        record["arms"][name] = fit.retain(cache/key/(name+".npz"),result,verify)
    check(record["arms"]["late"]==old["arms"]["joint"] and
          record["arms"]["nominal"]==old["arms"]["joint_only"],"Earlier physical controls changed")
    return record


def visit(args, submit: bool, callback) -> dict:
    import cv2
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rows = selected(args.pilot)
    active = None
    result = {}
    with sdpa_kernel_context("math"),h5py.File(joint.clips.SOURCE,"r") as archive, \
            ProcessPoolExecutor(args.workers,mp_context=get_context("spawn")) as pool:
        for key,meta in rows.items():
            if active!=meta["weight"]:
                active = meta["weight"]
                model,nets = networks(active,submit)
                signature = fit.hashes(model)
            result[key] = callback(model,nets,archive,pool,key,meta)
            check(not torch.cuda.is_initialized() and fit.hashes(model)==signature,"Frozen model changed")
    return result


def seal(path: Path, value: dict, verify: bool) -> None:
    save(path,value,verify)
    if verify:
        save(path.with_suffix(".verified.json"),dict(record=sha(path)),False)


def collect(args) -> None:
    spec = design(args.pilot)
    folder,cache = roots(args.pilot)
    save(folder/"design.json",spec,args.verify)

    def callback(*inputs):
        key = inputs[-2]
        record = submit_cell(*inputs,folder,cache,args.verify)
        file = folder/"cells"/(key+".json")
        save(file,record,args.verify)
        print("Submitted contact feedback",key,flush=True)
        return sha(file)

    result = visit(args,True,callback)
    check(spec==design(args.pilot),"Experiment drift")
    seal(folder/"receipts.json",dict(cells=result,design=sha(folder/"design.json")),args.verify)
    print("Verified contact feedback submissions",len(result),len(fb.ARMS),flush=True)


def options() -> argparse.Namespace:
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--pilot",type=int,default=0)
    mode.add_argument("--verify",action="store_true")
    cli.add_argument("--workers",type=int,default=5)
    args = cli.parse_args()
    check(args.pilot>=0 and 1<=args.workers<=8,"Wrong pilot or pool size")
    return args


if __name__=="__main__":
    collect(options())
