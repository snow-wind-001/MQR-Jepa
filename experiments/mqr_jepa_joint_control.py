"""Use two signed first-stage linearizations and physically replan on each policy's own RGB."""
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
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_development_scale as scales
from experiments import mqr_jepa_object_control as object_study
from experiments import mqr_jepa_staged_clear as restricted
from experiments import mqr_jepa_staged_control as previous
from mqr.jepa import joint_control as control

base, clips, fit, sha = previous.base, previous.clips, previous.fit, previous.sha
OUT, CACHE = clips.OUT/"joint", clips.CACHE/"joint"
METHODS = {"joint":"ring","reset":"ring_reset","swap":"ring_swap","current":"ring_current",
           "no_dream":"ring_no_dream", **{k:k for k in ("gru","last","commuting","sum","fifo")}}
PREFIXES = ("frozen","backward","contact","actor_ring",*METHODS,
            "free","positive","negative","increment","contact_limit")
ARMS = {**{("late" if p=="frozen" else p):(p,True) for p in PREFIXES}, "frozen":("frozen",False),
        "backward_only":("backward",False), "contact_only":("contact",False),
        "joint_only":("joint",False)}
PRIMARY = "joint"
MAIN = ("frozen","backward","contact","free","reset","swap","no_dream","gru")
EXTRA = ("commuting","sum","last","fifo","current","contact_limit","increment")
HISTORICAL = {"frozen":"frozen","late":"frozen_late","backward":"adjoint_frozen_late",
              "backward_only":"adjoint_frozen","actor_ring":"adjoint_ring_late"}
SOURCE = {"staged":"9757cd1d768f7c286e8e0e30bdb0a2072d2b871ac90c41ba9b96a0ea47dbc0b8",
          "live":"c2d4f091a3f1a99a2e128097f35a7f08803d90934e2303074a742d57616600a1",
          "contact":"ca297c96aeaea98ad7f584ed3ea720e19dd4434ad036c539da44821966eb1afa"}
LIVE = object_study.OUT/"online/live"


def root(pilot: int) -> tuple:
    folder = CACHE/(f"pilot{pilot}" if pilot else "native")
    return (folder if pilot else OUT), folder


def design(gpu: str, table: dict) -> dict:
    spec = base.design(table,gpu)
    files = (Path(__file__),Path(control.__file__),Path(restricted.__file__),
             Path(previous.__file__),Path(object_study.__file__),ROOT/"mqr/jepa/contact_path.py",
             ROOT/"analysis/mqr_jepa_joint_control.py",ROOT/"test_mqr_jepa_joint_control.py",
             ROOT/"analysis/mqr_jepa_joint_control_protocol.md",ROOT/"analysis/mqr_jepa_patch_control.py",
             ROOT/"analysis/mqr_jepa_adjoint_control.py",ROOT/"analysis/mqr_jepa_motion_control.py",
             ROOT/"analysis/mqr_jepa_predictor_source_signs.py",ROOT/"analysis/mqr_jepa_predictor_confirmation.py")
    paths = [k.OUT/n for k in (previous,object_study) for n in ("receipts.json","outcomes.json","design.json")]
    check(all(sha(p/"receipts.json")==SOURCE[k] for k,p in
              (("staged",previous.OUT),("contact",object_study.OUT),("live",LIVE))), "Different frozen inputs")
    spec.update(primary=PRIMARY, arms=list(ARMS), methods={k:list(v) for k,v in ARMS.items()},
                reference=SOURCE, family=list(MAIN), sensitivity=list(EXTRA), contact=METHODS,
                code={**spec["code"], **scales.provenance(),
                      **{str(p.relative_to(ROOT)):sha(p) for p in (*files,*paths)}})
    return spec


def initial(key: str) -> tuple:
    """Read only predictions and approved first-solve tensors, never post-action trajectory files."""
    records = []
    for source in (previous,object_study):
        receipt = read(source.OUT/"receipts.json")
        path = source.OUT/"cells"/(key+".json")
        check(sha(path)==receipt["cells"][key] and sha(source.OUT/"design.json")==receipt["design"],
              "Changed first-solve input")
        records.append(read(path))
    old, obj = records
    check(all(old[k]==obj[k] for k in ("origins","call","scale","limit"))
          and all(obj["first"][k]==v for k,v in old["initial"].items()),
          "Inconsistent actor history or images")
    def plan(name):
        return fit.retrieve(previous.CACHE/key/("first_"+name+".npz"),old["prefixes"][name]["first"])
    a, older = plan("adjoint_frozen"), plan("adjoint_ring")
    b = fit.retrieve(object_study.CACHE/key/"initial.npz",obj["first"])
    check(np.array_equal(a["first_proposed"],b["commands"]) and np.array_equal(a["prediction"],b["path"])
          and np.array_equal(a["first"],b["commands"]+a["first_step"])
          and np.array_equal(b["plan_off"],inverse_transform(b["commands"],np.asarray(old["scale"]))),
          "Contact and JEPA derivatives are evaluated on different inputs")
    return old,obj,a,older,b


def proposals(a: dict, actor: dict, b: dict, stats: np.ndarray, device: str) -> tuple:
    """Construct physical first commands without reading a hit, stop, or current robot state."""
    tensor = lambda v:torch.as_tensor(v,device=device)
    u,g,d = [tensor(a[k]) for k in ("first_proposed","first_gradient","first_step")]
    args = u,g,d,tensor(stats[1])
    inputs = {k:control.Linearization(*(tensor(b[v+"_"+name]) for name in control.Linearization._fields))
              for k,v in METHODS.items()}
    answer = {k:control.solve(*args,local) for k,local in inputs.items()}
    main = inputs[PRIMARY]
    answer.update(free=control.solve(*args,main,protect=False),
                  positive=control.solve(*args,main,common_radius=True),
                  negative=control.solve(*args,main,common_radius=True,reverse=True),
                  contact_limit=control.solve(u,g,torch.zeros_like(d),args[-1],main,protect=False))
    planned = dict(frozen=b["plan_off"], contact=b["plan_b"], backward=inverse_transform(a["first"],stats),
                   actor_ring=inverse_transform(actor["first"],stats))
    record = {}
    for key,item in answer.items():
        planned[key] = inverse_transform(item.actions.cpu().numpy(),stats)
        record.update({key+"_"+field:x.cpu().numpy() for field,x in item._asdict().items()})
    only = u+answer[PRIMARY].contact.reshape_as(u).to(u)
    planned["increment"] = inverse_transform(only.cpu().numpy(),stats)
    check(set(planned)==set(PREFIXES), "Unregistered prefix")
    record.update({"motor_"+k:x for k,x in planned.items()})
    return planned,record


def compare(key: str, cell: dict, old: dict, obj: dict) -> None:
    """The historical object branch applied B twice. Match B then L to the frozen live branch."""
    path = LIVE/"cells"/(key+".json")
    check(sha(path)==read(LIVE/"receipts.json")["cells"][key], "Changed contact reference")
    live = read(path)
    proposal = cell["prefixes"]["contact"]
    check(all(cell["arms"][k]==old["arms"][n] for k,n in HISTORICAL.items()) and
          cell["origins"]==live["origins"] and obj["first"]["plan_b"]==live["proposals"]["frozen"]["issued"]
          and live["arms"]["frozen"]==cell["arms"]["contact"]
          and proposal["calls"]==obj["groups"]["b"]["calls"] and
          all(obj["groups"]["b"]["arrays"][name]==value for name,value in proposal["after"].items()),
          "Different original control")


@torch.no_grad()
def execute(model, processor, readers, scale, archive, pool, key: str, meta: dict,
            cache: Path, verify: bool) -> dict:
    folder = cache/key
    old,obj,a,actor,b = initial(key)
    stats = np.asarray(old["scale"])
    plans,decision = proposals(a,actor,b,stats,fit.DEVICE)
    saved = fit.retain(folder/"plans.npz",decision,verify)
    baseline = base.physical.baseline(key,meta)
    origins = old["origins"]
    check(baseline["starts"]==origins and len(origins)==100, "Different origins")
    _,goal,private,history = base.physical.camera.inputs(restricted.selected(archive,origins),origins)
    s,limit = base.checked_input(baseline,scale,history)
    check(np.array_equal(s,stats) and limit==old["limit"], "Different action scale")
    cell = dict(origins=origins, decision=saved, prefixes={}, arms={})
    for first in PREFIXES:
        issued = plans[first]
        stage,slots,states = base.active(private,meta["draw"],issued,pool)
        after = dict(slots=slots,prefix=states)
        calls = [old["call"]]
        if len(slots):
            rgb = np.stack([stage[i][3] for i in slots])
            past = issued[slots,-5:].copy()
            fields,call = base.scene.observe(model,processor,scale,rgb,goal[slots],past,
                                             readers.readers,previous.STAGES)
            after.update(fields)
            calls.append(call)
            nominal = inverse_transform(fields["commands"],stats)
        cell["prefixes"][first] = dict(calls=calls,
            after=fit.retain(folder/("after_"+first+".npz"),after,verify))
        for name,(kind,enabled) in ARMS.items():
            if kind!=first:
                continue
            plan = (base.commands(readers,after,past,nominal,"late" if enabled else "off",limit,fit.DEVICE)
                    if len(slots) else np.empty_like(issued[:0]))
            item = base.observer.continue_from(private,meta["draw"],issued,plan,stage,slots,pool)
            if name=="frozen":
                base.physical.check_baseline(baseline,dict(calls=calls),dict(item,slots=slots,prefix=states))
            cell["arms"][name] = fit.retain(folder/(name+".npz"),item,verify)
    compare(key,cell,old,obj)
    return cell


def visit(args, gpu: str, table: dict, callback) -> dict:
    """Dispatch only signed development groups. The supplied HDF5 view excludes other rows."""
    import h5py
    import hdf5plugin  # noqa: F401
    import cv2
    from sdpa_policy import sdpa_kernel_context

    cv2.setNumThreads(0)
    inventory = read(fit.tokens.OUT)
    _,processor = fit.tokens.preprocess()
    norms = scales.scaling(None,table)
    groups = [k for w in TRAIN for k,v in sorted(table.items())
              if v["weight"]==w and v["panel"] in base.physical.PANELS]
    check(len(groups)==36 and len(set(groups))==36,"Bad development selection")
    result = {}
    with sdpa_kernel_context("math"), h5py.File(clips.SOURCE,"r") as archive, \
            ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("spawn")) as pool:
        for w in TRAIN[:1] if args.pilot else TRAIN:
            model,readers = fit.checkpoint(w,inventory["weights"][str(w)]),base.networks(w,gpu)
            locked = base.fingerprints(model,readers)
            for key in groups[:1] if args.pilot else groups:
                meta = table[key]
                if meta["weight"]==w:
                    result[key] = callback(model,processor,readers,norms[meta["panel"]],archive,pool,key,meta)
                    check(locked==base.fingerprints(model,readers), "Changed frozen networks")
            del model,readers
            gc.collect()
            torch.cuda.empty_cache()
    check(list(result)==(groups[:1] if args.pilot else groups),"Missing decisions")
    return result


def main(args) -> None:
    gpu = previous.e1.bind_gpu()
    table = base.observer.frames.groups()
    spec = design(gpu,table)
    folder,cache = root(args.pilot)
    clips.save(folder/"design.json",spec,args.verify)

    def cell(*fields):
        key = fields[-2]
        path = folder/"cells"/(key+".json")
        record = execute(*fields,cache,args.verify)
        clips.save(path,record,args.verify)
        print("Submitted joint control",key,flush=True)
        return sha(path)

    data = visit(args,gpu,table,cell)
    check(spec==design(gpu,base.observer.frames.groups()),"Changed inputs during trial")
    receipt = folder/"receipts.json"
    clips.save(receipt,dict(cells=data,design=sha(folder/"design.json")),args.verify)
    if args.verify:
        clips.save(receipt.with_suffix(".verified.json"),dict(record=sha(receipt)),False)
    print("Verified joint submissions",len(data),len(ARMS),flush=True)


def options() -> argparse.Namespace:
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--pilot",type=int,default=0)
    group.add_argument("--verify",action="store_true")
    cli.add_argument("--workers",type=int,default=4)
    args = cli.parse_args()
    check(args.pilot>=0 and 1<=args.workers<=8,"Invalid pilot or worker count")
    return args


if __name__=="__main__":
    main(options())
