"""Separate error against a demonstration from error under the actual policy commands."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_predictor_content as metric
from analysis.mqr_jepa_intact_audit import TRAIN, check, read, digest
from experiments import mqr_jepa_imagined_measure as observed

study = observed.study
e1, fit = observed.e1, observed.fit
OUT = study.BASE/"alignment.json"


def distance(actual: np.ndarray, target: np.ndarray) -> dict:
    """Per-sample position, angle in degrees, speed, and the original geometric goal."""
    if (actual.ndim != 3 or actual.shape[2] != 7 or actual.shape != target.shape
            or not np.isfinite(actual).all() or not np.isfinite(target).all()):
        raise ValueError("Expected aligned [N,T,7] physical states")
    d = actual.astype(float)-target.astype(float)
    angle = np.abs(np.arctan2(np.sin(d[:,:,4]), np.cos(d[:,:,4])))
    xy = np.linalg.norm(d[:, :, :4], axis=2)
    return dict(pusher=np.linalg.norm(d[:,:,:2], axis=2), object=np.linalg.norm(d[:,:,2:4], axis=2),
                yaw=angle*180./np.pi, speed=np.linalg.norm(d[:,:,5:], axis=2), location=xy,
                goal=(xy < 20.) & (angle < np.pi/9.))


def errors(predicted: np.ndarray, demo: np.ndarray, real: np.ndarray, state: np.ndarray,
           target: np.ndarray, hits: np.ndarray) -> dict:
    """All metrics retain per-origin denominators and explicit time indices."""
    if (predicted.ndim != 3 or predicted.shape[1] != 5 or demo.shape != real.shape
            or demo.shape != (len(predicted), 6, predicted.shape[2])
            or state.shape != target.shape or state.shape != (len(predicted),6,7)
            or hits.shape != (len(predicted),25) or hits.dtype != np.bool_):
        raise ValueError("Misaligned trajectories")
    predicted, demo, real = (a.astype(float) for a in (predicted,demo,real))
    p, y, z = predicted, demo[:,1:], real[:,1:]
    g = y[:, -1:]
    def mse(a,b):
        return np.square(a-b).mean(2)

    goal = distance(state[:,1:], np.broadcast_to(target[:, -1:], state[:,1:].shape))
    check(np.array_equal(goal["goal"], hits[:,4::5]), "Inconsistent 5-step hits")
    trajectory = distance(state[:,1:], target[:,1:])
    current = distance(state[:,:1], target[:,:1])
    born = np.where(hits.any(1), hits.argmax(1)+1, 0)
    return dict(imagined=mse(p,g), measured=mse(z,g), model=mse(p,z), path=mse(p,y), replay=mse(z,y),
                imagined_motion=np.square(np.diff(np.concatenate([demo[:,:1],p],1),axis=1)).mean(2),
                measured_motion=np.square(np.diff(real,axis=1)).mean(2),
                original_motion=np.square(np.diff(demo,axis=1)).mean(2),
                match_real=metric.retrieval(p,z)[0], match_demo=metric.retrieval(p,y)[0],
                real_ceiling=metric.retrieval(z,z)[0], demo_ceiling=metric.retrieval(y,y)[0],
                initial_mse=mse(demo[:,:1],real[:,:1]), hit=hits.any(1)[:,None], first=born[:,None],
                **{"initial_"+k:v for k,v in current.items()},
                **{"path_"+k:v for k,v in trajectory.items()}, **goal)


def alignment(x: dict, y: dict) -> dict:
    """Paired fifth-block directions. A tie is never counted as an improvement."""
    def delta(key):
        return x[key][:,:,-1].astype(float)-y[key][:,:,-1].astype(float)
    img, phys = delta("imagined"), delta("measured")
    a, b = img < 0, phys < 0
    return dict(both=a & b, imagined_only=a & ~b, measured_only=~a & b, neither=~a & ~b,
                gap=phys-img, **{k:delta(k) for k in ("imagined", "measured", "model", "location",
                                                     "yaw", "pusher", "object", "hit", "goal")})


def summary(rows: dict) -> dict:
    result = {}
    for key, x in rows.items():
        check(x.shape[:2] == (3, 372) and x.shape[2] in (1,5) and np.isfinite(x).all(), "Bad metric")
        result[key] = dict(mean=float(x.mean()), times=x.mean((0,1)).tolist(),
                           final=float(x[:,:,-1].mean()), weights=x[:,:,-1].mean(1).tolist())
    first = rows["first"].ravel()
    result["first"]["histogram"] = np.bincount(first, minlength=26).tolist()
    result["first"]["conditional"] = float(first[first>0].mean()) if np.any(first) else None
    return result


def compare(rows: dict, arm: str, reference: str) -> dict:
    pairs = alignment(rows[arm],rows[reference])
    result = {k:metric.contrast(x) for k,x in pairs.items()}
    modes = ("both", "imagined_only", "measured_only", "neither")
    result["directions"] = {k:int(pairs[k].sum()) for k in modes}
    check(sum(result["directions"].values()) == 3*372, "Incomplete paired attribution")
    return result


def validate_inputs(gpu: str) -> tuple:
    import h5py
    import hdf5plugin  # noqa: F401

    _, raw, manifest, proposals = observed.inventory(gpu)
    book = read(observed.OUT)
    check(book["source"] == e1.sha256_file(study.OUT) and book["code"] == observed.versions()
          and book["gpu"] == gpu and book["arms"] == list(observed.ARMS)
          and book["seed"] == observed.SEED and set(book["records"]) == set(map(str,TRAIN))
          and all(set(v) == set(observed.ARMS) for v in book["records"].values()), "Changed measurements")
    with h5py.File(study.clips.SOURCE,"r") as archive:
        source = observed.data(archive, manifest, raw, False)
    check(book["source_state"] == digest(source["states"]), "Different physical sources")
    teacher = read(study.learned.parent.OUT)
    check(teacher["sources"] == manifest["windows"][4480:] and
          teacher["code"] == study.learned.parent.versions(), "Different forecast origins")
    return book, source, proposals, teacher["panels"]


def audit(verify: bool) -> None:
    sha = e1.sha256_file(observed.OUT)
    book, src, submissions, teachers = validate_inputs(os.environ["CUDA_VISIBLE_DEVICES"])
    rows, restored, anchor = {}, {}, None
    for w in TRAIN:
        records = book["records"][str(w)]
        frozen = teachers[str(w)]["frozen"]
        teacher = fit.retrieve(study.learned.parent.CACHE/f"{w}-frozen.npz",frozen)
        demo = teacher["projected"][:, :6]
        plans = {m:fit.retrieve(study.path(w,m), rec) for m,rec in submissions[str(w)].items()}
        study.validate(plans, frozen)
        for m in observed.ARMS:
            if m == "expert":
                commands, predicted = src["expert"],teacher["roll"][:,:5]
            else:
                commands = observed.inverse_transform(plans[m]["actions"],src["scale"])
                predicted = plans[m]["prediction"]
            base = records[m]
            check(base["commands"] == digest(commands), "Measured the wrong actions")
            data = fit.retrieve(observed.path(w,m),base["measured"])
            if anchor is None:
                anchor = data
            check(np.array_equal(data["initial_rgb"],anchor["initial_rgb"]) and
                  np.array_equal(data["initial_rgb_mae"],anchor["initial_rgb_mae"]) and
                  np.array_equal(data["state"][:,0],anchor["state"][:,0]), "Unmatched reset")
            if m == "expert":
                first = book["records"][str(TRAIN[0])][m]
                check(base["commands"] == first["commands"] and all(
                    base["measured"][k] == first["measured"][k] for k in ("images","hits","state")),
                    "Expert replay drift")
            if m == study.PRIMARY+"_off":
                check(base == records["frozen"], "Disabled physical check")
            report = errors(predicted, demo, data["z"], data["state"], src["states"], data["hits"])
            for key,metric_rows in report.items():
                rows.setdefault(m,{}).setdefault(key,[]).append(metric_rows)
            reset = data["reset_prediction"].astype(float)
            check(reset.shape == predicted.shape and np.isfinite(reset).all(), "Bad reset rollout")
            for key, values in (("imagined", demo[:, -1:]), ("model", data["z"][:,1:])):
                restored.setdefault(m,{}).setdefault(key,[]).append(np.square(reset-values).mean(2))
        print("Checked actor measurements",w,flush=True)
    rows = {m:{k:np.stack(v) for k,v in arm.items()} for m,arm in rows.items()}
    alternate = {m:{**rows[m], **{k:np.stack(v) for k,v in measures.items()}}
                 for m,measures in restored.items()}
    table = {m:summary(v) for m,v in rows.items()}
    pairs = {m+"_minus_"+ref:compare(rows,m,ref) for m in observed.ARMS
             for ref in ("frozen",study.PRIMARY) if m != ref}
    changed = {m+"_minus_"+ref:compare(alternate,m,ref) for m in observed.ARMS
               for ref in ("frozen",study.PRIMARY) if m != ref}
    for m in observed.ARMS:
        for k in restored[m]:
            rows[m]["reset_"+k] = alternate[m][k]
            table[m]["reset_"+k] = summary(alternate[m])[k]
    values = {m+"__"+k:v for m,arm in rows.items() for k,v in arm.items()}
    score_rows = fit.retain(study.CACHE/"alignment.npz",values,verify)
    check(sha == e1.sha256_file(observed.OUT) and book["code"] == observed.versions(),
          "Measurement inputs changed")
    score = dict(receipt=sha, code=e1.sha256_file(Path(__file__)), contrasts=pairs, rows=score_rows,
                 reset_contrasts=changed,
                 summary=table, reset=dict(rgb_mae=float(anchor["initial_rgb_mae"].mean()),
                                             identical=int((anchor["initial_rgb_mae"] == 0.).sum())))
    study.clips.save(OUT,score,verify)
    print("Verified imagined diagnostics",len(observed.ARMS),372*3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    audit(parser.parse_args().verify)
