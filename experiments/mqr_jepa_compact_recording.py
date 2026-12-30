"""Score old UR5 streams prequentially with bounded causal command and visual heads."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_recording as old
from mqr.jepa import compact_recording as unit

OUT, CACHE = old.OUT.parent/"compact", old.CACHE.parent/"compact"
SEED = 49031
save, sha = old.save,old.sha


def conditions(task: str) -> dict:
    """Representation, dictionary size, use of the current-image skip connection."""
    check(task in old.HEADS,"Unknown output task")
    visual = task!="policy"
    result = {m:(m,256,visual) for m in unit.MODES if m!="no_jepa" or visual}
    for m in ("ring","none"):
        result[m+"_64"] = (m,64,visual)
        if visual:
            result[m+"_absolute"] = (m,256,False)
    if visual:
        result.update(flat_absolute=("flat",256,False),ema_absolute=("ema",256,False))
    return result


def inventory(pilot: bool) -> tuple:
    """The pilot only opens the support NPZ. The original inventory rebuilds all splits."""
    if not pilot:
        return old.parent.inventory()
    parent = read(old.prior.OUT)
    label = f"{old.prior.VIEWS[0]}-s{TRAIN[0]}"
    receipt = parent["panels"][label]["support"]
    meta = old.prior.real.DEFAULT_DIR/f"support-{label}.json"
    check(parent["design"]==sha(old.prior.BASE/"design.json") and receipt["source"]==sha(meta),
          "Unpinned support archive")
    # load_checked verifies each support array against this pinned metadata.
    return {"support":{}},{label:{"support":receipt}}


def design(gpu: str) -> dict:
    required = [Path(__file__),Path(unit.__file__),ROOT/"analysis/mqr_jepa_compact_recording.py",
                ROOT/"test_mqr_jepa_compact_recording.py",ROOT/"analysis/mqr_jepa_compact_recording_protocol.md",
                *(old.OUT/k for k in ("design.json","submitted.json","scores.json"))]
    hashes = {str(p.relative_to(ROOT)):sha(p) for p in required}
    prior = old.design(gpu)
    check(prior==read(old.OUT/"design.json") and read(old.OUT/"scores.json")["submitted"]==
          sha(old.OUT/"submitted.json"),"Previous recording experiment changed")
    return dict(**{k:prior[k] for k in ("gpu","cameras","weights","support","episodes","batch","scope")},
        heads={k:{m:list(v) for m,v in conditions(k).items()} for k in old.HEADS},
        primary="ring", jitter=unit.JITTER, penalty=unit.PENALTY, seed=SEED, max_pending=unit.MAX_PENDING,
        code={**prior["code"],**hashes})


def anchor_indices(n: int, width: int) -> np.ndarray:
    if n<width or not 1<=width<=unit.WIDTH:
        raise ValueError("Insufficient distinct support rows")
    return np.random.default_rng(SEED).permutation(n)[:width]


def simulate(data: dict, task: str, first: int, end: int) -> tuple:
    """Separate input and label calls, with the same target stream for each competing model."""
    ids = data["starts"][:,0]
    fit,batches = old.schedule(ids,first,end)
    cap = old.threshold(old.tensor(data["raw"][fit,25:])) if task=="policy" else None
    initial,parts = old.inputs(data,fit,task)
    target = old.labels(data,fit,task,cap)
    results, reports, coordinates = {},{},{}
    for name,(mode,width,skip) in conditions(task).items():
        main = name=="ring"
        chart = unit.Chart.fit(initial,parts,mode)
        support = chart.inputs(initial,parts)
        anchors = anchor_indices(len(fit),width)
        basis = unit.Dictionary.fit(support,torch.as_tensor(anchors,device=target.device))
        phi = basis.features(support)
        y = target-initial.frames[:,5] if skip else target
        learner = unit.BoundedRidge(phi,y)
        frozen = learner.coefficients()
        shams = {}
        shift = torch.zeros_like(learner.center)
        if main:
            shams["wrong"] = unit.BoundedRidge(phi,y)
            if skip:
                shams["wrong_change"] = unit.BoundedRidge(phi,y)
        logs = []
        threshold = 0 if cap is None else cap.numel()*cap.element_size()
        resident = chart.nbytes+basis.nbytes+learner.nbytes+threshold
        controls = (sum(model.nbytes for model in shams.values())+
                    (frozen.numel()+shift.numel())*frozen.element_size())
        pending = context_peak = 0
        projected = [phi.detach().cpu().numpy().copy()]
        for j,rows in enumerate(batches):
            visible,parts1 = old.inputs(data,rows,task)
            features = basis.features(chart.inputs(visible,parts1))
            projected.append(features.detach().cpu().numpy().copy())
            altered = {k:basis.features(chart.inputs(visible,parts1,k)) for k in unit.VARIANTS} if main else {}
            check(learner.rows==rows[0] and learner.round==j and learner.pending is None,
                  "Wrong prediction time")
            values = learner.submit(j,features,**altered)
            pending = max(pending,learner.pending_bytes)
            current = visible.frames[:,5].clone() if skip else 0.
            if skip:
                context_peak = max(context_peak,current.numel()*current.element_size())
            before = features@frozen+learner.center
            outputs = {name:values.pop("online"),name+"_fixed":before}
            if main:
                outputs.update(values,mean=before+shift/learner.rows)
                for k,sham in shams.items():
                    outputs[k] = sham.submit(j,features)["online"]
            issued = {}
            for k,value in outputs.items():
                answer = value+current if skip else value
                a = answer.detach().cpu().numpy().copy()
                check(np.isfinite(a).all(),"Invalid forecast")
                results.setdefault(k,[]).append(a)
                issued[k] = digest(a)
            logs.append(dict(step=j,rows=len(rows),prefix=learner.rows,issued=issued,
                             coordinates=digest(features.cpu().numpy())))
            del visible,parts1
            # No later input is needed for an update beyond the new labels themselves.
            actual = old.labels(data,rows,task,cap)
            residual = actual-current
            learner.reveal(j,residual)
            if main:
                order = unit.history.permute_targets(torch.as_tensor(ids[rows],device=target.device))
                shams["wrong"].reveal(j,actual[order]-current)
                if skip:
                    shams["wrong_change"].reveal(j,residual[order])
                shift += (residual-learner.center).sum(0)
            check(learner.nbytes+basis.nbytes+chart.nbytes+threshold==resident and not learner.pending_bytes,
                  "Unbounded readout state")
        check(learner.round==len(batches) and learner.rows==(ids<end).sum()
              and all(v.round==learner.round for v in shams.values()), "Wrong update count")
        reports[name] = dict(rounds=logs,anchors=anchors.tolist(),input_width=support.size(1),
            bytes=dict(chart=chart.nbytes,dictionary=basis.nbytes,learner=learner.nbytes,
                       threshold=threshold,resident=resident,pending_max=pending,
                       context_max=context_peak,controls=controls,control_pending_max=len(shams)*pending))
        coordinates[name] = np.concatenate(projected)
    return {k:np.concatenate(v) for k,v in results.items()},dict(
        limit=None if cap is None else float(cap),logs=reports),coordinates


@torch.inference_mode()
def main(verify: bool, pilot: bool) -> None:
    gpu = old.e1.bind_gpu()
    spec = design(gpu)
    archive,_ = inventory(pilot)
    dest,cache = (CACHE/"pilot",CACHE/"pilot") if pilot else (OUT,CACHE/"native")
    save(dest/"design.json",spec,verify)
    records = {}
    for w in TRAIN:
        for view in old.prior.VIEWS:
            label = f"{view}-s{w}"
            src = old.combine(old.prior.load(gpu,view,w,archive))
            check(len(src["starts"])==(558 if pilot else 909),"Unexpected UR5 split")
            records[label] = {}
            for task in old.HEADS:
                values,summary,phi = simulate(src,task,72 if pilot else 80,80 if pilot else 136)
                saved = old.prior.fit.retain(cache/f"{label}-{task}.npz",values,verify)
                coords = old.prior.fit.retain(cache/f"{label}-{task}-phi.npz",phi,verify)
                records[label][task] = dict(arrays=saved,coordinates=coords,**summary)
                print("Submitted bounded recording",label,task,len(values),flush=True)
            if pilot:
                break
        if pilot:
            break
    check(spec==design(gpu) and len(records)==(1 if pilot else 6),"Changed recording protocol")
    save(dest/"submitted.json",dict(design=sha(dest/"design.json"),cells=records,pilot=pilot),verify)
    if verify:
        save(dest/"submitted.verified.json",dict(record=sha(dest/"submitted.json")),False)
    print("Verified bounded recording",len(records),flush=True)


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    variants = cli.add_mutually_exclusive_group()
    variants.add_argument("--pilot", action="store_true")
    variants.add_argument("--verify", action="store_true")
    return cli.parse_args()


if __name__=="__main__":
    args = options()
    main(args.verify,args.pilot)
