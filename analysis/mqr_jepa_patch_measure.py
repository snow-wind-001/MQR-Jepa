"""Audit mask submissions with independent connectivity and scoring-only pose probes."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_patch_teacher as targets
from analysis import mqr_jepa_region as probe
from analysis import mqr_jepa_region_union as manual
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from analysis.mqr_jepa_predictor_content import contrast
from experiments import mqr_jepa_patch_measure as run

fit, stream, rp, clips = run.fit, run.stream, run.rp, run.clips
OUT = stream.OUT/"mask_readout.json"
CACHE = stream.CACHE/"readout"


def inventory() -> dict:
    items = read(run.OUT)
    run.trained.records(items["gpu"])
    check(items["design"] == run.design() and set(items["records"]) == set(map(str,TRAIN))
          and all(set(rec)==set(stream.keys("probe")+stream.keys("evaluation"))
                  for rec in items["records"].values()), "Missing spatial input")
    return items


def scoring(part: str) -> np.ndarray:
    check(part in ("probe","evaluation"), "Improper use of scoring labels")
    data = stream.data
    book = read(data.OUT/"score.json")
    check(book["design"]==run.sha(data.OUT/"clips.json")
          and set(book["states"]) == set(stream.keys("probe")+stream.keys("evaluation")),
          "Unpaired labels")
    values = np.concatenate([clips.load(data.CACHE/"score"/(k+".npy"),book["states"][k])
                             for k in stream.keys(part)])
    check(values.shape == (stream.SETTINGS[part],11,7) and np.isfinite(values).all(), "Wrong frames")
    return values


def iou_counts(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Preserve counts for both-empty pairs, which have no IoU."""
    check(predicted.shape == target.shape and predicted.dtype == target.dtype == np.bool_,
          "Mismatched masks")
    return np.stack([(predicted & target).sum((-2,-1)), (predicted | target).sum((-2,-1)),
                     predicted.sum((-2,-1)), target.sum((-2,-1))],axis=-1)


def recolored(x: np.ndarray, centers: np.ndarray, rule: str, packed: np.ndarray) -> None:
    """Only change the rendering palette, never the intended object masks."""
    check(x.ndim == 4 and x.shape[1:] == (224,224,3) and len(x) == len(packed)
          and centers.shape == (2,3), "Wrong color reference")
    order = [2,0,1]
    new = np.stack([manual.visual(frame[...,order], centers[:,order], rule) for frame in x])
    check(np.array_equal(new, targets.decode(packed)), "Color shift changed the teacher")


def check_palette(labels: dict) -> int:
    spec, rows = run.teacher.sources()
    check(spec == labels["design"], "Teacher construction changed")
    centers = np.array(spec["measurement"]["colors"][:2])
    n = 0
    for key in stream.keys("evaluation"):
        pictures = run.teacher.union.rgb.image_block(key, rows[key]["pixels"])[:,5]
        for rule in run.teacher.RULES:
            truth = clips.load(run.teacher.path(key,rule),labels["samples"][key][rule])[:,5]
            recolored(pictures,centers,rule,truth)
        n += len(pictures)
    check(n == stream.SETTINGS["evaluation"], "Unpaired color control")
    return n


def connected(bits: np.ndarray, gt: np.ndarray, rule: str, cross: bool) -> dict:
    """Apply each component rule to the same binary predictions."""
    predictions, targets_rgb = targets.decode(bits), targets.decode(gt)
    values = dict(iou=iou_counts(predictions, targets_rgb))
    for group in (run.teacher.RULES if cross else (rule,)):
        seq = [manual.moments(manual.mask(x,group)) for x in predictions.reshape(-1,224,224)]
        features = np.stack(seq).reshape(*bits.shape[:2],2,9)
        values["features" if group==rule else "alternative"] = features
    return values


def decode_piece(args: tuple) -> tuple:
    w,key,stage,rule,labels,signed,verify = args
    gt = clips.load(run.teacher.path(key,rule),labels)
    tag = stage+"_"+rule
    records = {}
    layouts = run.LAYOUTS if key.startswith("evaluation-") else ("own",)
    for name in layouts:
        arm = tag+"_"+name
        packed = clips.load(run.filename(w,key,arm),signed[arm])
        if name=="own":
            original = packed
        elif name=="reverse":
            check(np.array_equal(packed, original[:, :, ::-1]), "Reversed spatial order differs")
        elif name=="average":
            check((packed==packed[:,:,:1]).all(), "Layout carries unintended spatial variation")
        required = gt if name in rp.LAYOUTS else gt[:,5:6]
        check(required.shape == packed.shape, "Different physical measurement times")
        computed = connected(packed,required,rule,name=="own")
        records.update({name+"_"+k:v for k,v in computed.items()})
    receipt = fit.retain(CACHE/str(w)/(key+"-"+tag+".npz"), records, verify)
    return str(w),key,tag,receipt


def visibility(stats: np.ndarray) -> dict:
    intersection, union, pos, truth = np.moveaxis(stats, -1, 0)
    check(stats.shape[-2:] == (2,4) and (stats >= 0).all() and (intersection <= pos).all()
          and (intersection <= truth).all() and (union <= 224**2).all()
          and np.array_equal(pos+truth,intersection+union),
          "Invalid intersections")
    out = {}
    for j,k in enumerate(("pusher","object")):
        valid = union[...,j] > 0
        values = intersection[...,j][valid]/union[...,j][valid]
        out[k] = dict(iou=float(values.mean()) if values.size else None, empty=int((~valid).sum()),
                      frames=int(valid.size), predicted=int((pos[...,j] > 0).sum()),
                      truth=int((truth[...,j] > 0).sum()))
    return out


def positions(x: np.ndarray, support: np.ndarray, y: np.ndarray, offset: bool) -> tuple:
    """Use only matching normal-layout probe sources to learn the conversion to pose."""
    fitted, masks, counts = [], [], []
    truth = probe.axes(support)
    for slot, axis, flag, features in ((0,slice(0,2),7,[0,1]),
                                      (1,slice(2,4),8 if offset else 7,[0,1,4,5] if offset else [0,1]),
                                      (1,slice(4,6),8,[4,5])):
        a,b = x[:,:,slot],y[:,:,slot]
        good = a[:,:,flag] > 0
        training = a[...,features]
        count = int(good.sum())
        if count > len(features)+1:
            estimated = probe.probe(training,truth[:,:,axis],good,b[...,features])
            masks.append(b[:,:,flag]>0)
        else:
            estimated = np.zeros((*b.shape[:2],2))
            masks.append(np.zeros(b.shape[:2],dtype=bool))
        fitted.append(estimated)
        counts.append(count)
    out = np.dstack(fitted)
    check(np.isfinite(out).all(), "Nonfinite pose readout")
    masks[2] &= np.linalg.norm(out[...,4:6],axis=-1)>1.e-12
    return out,np.stack(masks,axis=-1),counts


def statistics(err: dict, available: np.ndarray) -> dict:
    result = dict(n=int(available.shape[0]*available.shape[1]),
                  joint=int(err["joint"].sum()), coverage=available.sum((0,1)).tolist())
    for j,key in enumerate(("pusher","object","yaw","position")):
        use = available[...,j] if j < 3 else available[:,:,:2].all(2)
        v = err[key][use]
        result[key] = dict(n=int(use.sum()), mean=float(v.mean()) if len(v) else None,
                           median=float(np.median(v)) if len(v) else None)
    return result


def changes(axes: np.ndarray) -> np.ndarray:
    """Return successive t0, t25 and t50 displacements and circular direction differences."""
    check(axes.ndim == 3 and axes.shape[1:] == (11,6) and np.isfinite(axes).all(), "Wrong episode axes")
    parts = axes[:,::5]
    direction = np.arctan2(parts[...,5],parts[...,4])
    shift = np.diff(direction,axis=1)
    return np.dstack((np.diff(parts[...,:4],axis=1), np.cos(shift), np.sin(shift)))


def motion(predicted: np.ndarray, actual: np.ndarray, valid: np.ndarray) -> tuple:
    check(actual.shape == predicted.shape and valid.shape == (*actual.shape[:2],3)
          and valid.dtype==np.bool_, "Motion alignment error")
    ok = valid[:,0:10:5] & valid[:,5:11:5]
    errors = probe.errors(changes(predicted),changes(actual),ok)
    result = {}
    for j,key in enumerate(("first","second")):
        result[key] = statistics({k:v[:,j:j+1] for k,v in errors.items()},ok[:,j:j+1])
    return result,errors,ok


def score_tag(w: int, tag: str, checked: dict, support: np.ndarray, held: np.ndarray, verify: bool) -> tuple:
    def group(part):
        arrays = [fit.retrieve(CACHE/str(w)/(key+"-"+tag+".npz"),checked[key][tag])
                  for key in stream.keys(part)]
        return {k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
    x,y = group("probe"),group("evaluation")
    reports, scores, rows = {}, {}, {}
    for arm in (*run.LAYOUTS,"cross"):
        label = "own_alternative" if arm=="cross" else "own_features"
        feature = label if arm=="cross" else arm+"_features"
        target = probe.axes(held if arm in (*rp.LAYOUTS,"cross") else held[:,5:6])
        record = reports[arm] = {}
        if arm!="cross":
            record["mask"] = visibility(y[arm+"_iou"])
        for offset in (False,True):
            method = "offset" if offset else "centroid"
            predicted, available, counts = positions(x[label],support,y[feature],offset)
            err = probe.errors(predicted,target,available)
            record[method] = dict(support=counts, **statistics(err,available))
            name = arm+"_"+method
            rows[name+"_valid"] = available
            rows.update({name+"_"+k:v for k,v in err.items()})
            scores[name] = err["joint"].astype(float).mean(1)
            if arm=="own":
                summary,moved,found = motion(predicted,target,available)
                record[method]["motion"] = summary
                rows[name+"_motion_valid"] = found
                rows.update({name+"_motion_"+k:v for k,v in moved.items()})
    saved = fit.retain(CACHE/str(w)/(tag+"-errors.npz"),rows,verify)
    return dict(summary=reports,arrays=saved),scores


def pairs(all_scores: dict) -> dict:
    """One draw for a source is shared across all its time points and three weights."""
    comparisons = {}
    for rule in run.teacher.RULES:
        for estimator in ("centroid","offset"):
            def series(stage, name):
                return np.stack([all_scores[str(w)][stage+"_"+rule][name+"_"+estimator] for w in TRAIN])
            full = series("late","own")
            row = comparisons[rule+"_"+estimator] = {}
            for method in ("reverse","average","cross"):
                row["late_minus_"+method] = contrast(full-series("late",method))
            for stage in rp.STAGES:
                if stage != "late":
                    row["late_minus_"+stage] = contrast(full-series(stage,"own"))
                row[stage+"_shift_minus_original25"] = contrast(series(stage,"shift25")-series(stage,"original25"))
    return comparisons


def audit(verify: bool, workers: int) -> None:
    signed = inventory()
    labels = read(run.teacher.OUT)
    check(1 <= workers <= 8 and read(targets.OUT)["source"] == run.sha(run.teacher.OUT), "Changed masks")
    matched = check_palette(labels)
    jobs = [(w,key,stage,rule,labels["samples"][key][rule],row,verify)
            for w,records in signed["records"].items() for key,row in sorted(records.items())
            for stage in rp.STAGES for rule in run.teacher.RULES]
    pieces = {str(w):{} for w in TRAIN}
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        for w,key,tag,signature in pool.map(decode_piece,jobs):
            pieces[w].setdefault(key,{})[tag] = signature
            print("Reconstructed spatial masks", w,key,tag, flush=True)
    support, held = scoring("probe"),scoring("evaluation")
    detail, scores = {}, {}
    for w in pieces:
        detail[w],scores[w] = {},{}
        for stage in rp.STAGES:
            for rule in run.teacher.RULES:
                name = stage+"_"+rule
                detail[w][name],scores[w][name] = score_tag(int(w),name,pieces[w],support,held,verify)
    check(len(jobs)==216 and inventory()==signed, "Incomplete or changed spatial submissions")
    result = dict(inputs=run.sha(run.OUT), labels=run.sha(stream.data.OUT/"score.json"), recolored=matched,
                  checked=pieces, records=detail, contrasts=pairs(scores))
    clips.save(OUT,result,verify)
    print("Verified paired spatial readouts", len(jobs), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=3)
    cli.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    audit(args.verify,args.workers)
