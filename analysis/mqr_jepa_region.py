"""Check RGB components independently, then probe state on the scoring-only sources."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_region as run

data, sha = run.data, run.sha256_file
OUT = run.OUT/"readout.json"


def connected(mask: np.ndarray) -> np.ndarray:
    """SciPy components in scan order, spatial moments with real-valued arithmetic."""
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    if not count:
        return np.zeros(9)
    sizes = np.bincount(labels.ravel())[1:]
    best = int(np.argmax(sizes))
    n = int(sizes[best])
    if n < 12:
        return np.zeros(9)
    j, i = np.nonzero(labels == best+1)
    cx, cy = i.sum()/n, j.sum()/n
    x, y = i-cx, j-cy
    d = np.sqrt((x @ x+y @ y)/n)
    u, v = (np.mean(x*x-y*y)/d**2, np.mean(2.*x*y)/d**2)
    a, b = (np.mean(x*(x*x-3*y*y))/d**3, np.mean(y*(3*x*x-y*y))/d**3)
    p, q = u*a+v*b, u*b-v*a
    length = np.hypot(p, q)
    return np.array([cx, cy, n, d, p/length if length >= .02 else 0., q/length if length >= .02 else 0.,
                     length, 1., float(length >= .02)])


def reference(frame: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """Integer distances in half-intensity units. No table from the collector."""
    x, y, z = (2*v.astype(np.int32) for v in np.moveaxis(frame, -1, 0))
    result = []
    for a, b, c in (colors*2).astype(np.int32):
        mask = ((x-a)**2+(y-b)**2+(z-c)**2) < 56**2
        result.append(connected(mask))
    return np.stack(result)


def palette(images: np.ndarray) -> np.ndarray:
    """Independent ranking with a sparse histogram over base-32 RGB codes."""
    counts = {}
    for sample in images.reshape(-1, 224, 224, 3):
        rows = sample.reshape(-1,3).astype(np.int32)
        keys = (rows[rows.max(1)-rows.min(1)>25] >> 3) @ np.array([1024,32,1])
        for k,n in zip(*np.unique(keys, return_counts=True), strict=True):
            counts[int(k)] = counts.get(int(k),0)+int(n)
    chosen = []
    for key in sorted(counts, key=lambda i:(-counts[i], i)):
        center = np.array([key//1024, key//32 % 32, key % 32])*8.+3.5
        if all(np.square(center-c).sum() >= 3969. for c in chosen):
            chosen.append(center)
            if len(chosen) == 3:
                return np.stack(chosen)
    raise ValueError("Missing colors")


def check_palette(design: dict, samples: dict, record: dict, expected: dict) -> None:
    key = "fit-000"
    rgb = run.image_block(key, samples[key]["pixels"])[:, [0,5,10]]
    colors = palette(rgb)
    check(np.array_equal(colors, expected["colors"]), "Changed color assignment")
    measured = data.clips.load(run.CACHE/(key+".npy"), record[key])[:, [0,5,10]]
    measured = measured[:, :, np.argsort(expected["indices"])]
    x = data.clips.load(data.CACHE/"command"/(key+".npy"), samples[key]["command"])
    motion = x.astype(float).reshape(64,2,25,2).sum(2)*design["normalization"]["std"]
    motion += 25*np.asarray(design["normalization"]["mean"])
    speed, correlation = [], []
    for j in range(3):
        visible = (measured[:, 1:, j, 7]+measured[:, :-1, j, 7]) == 2
        d = np.diff(measured[:, :, j, :2], axis=1)[visible]
        speed.append(np.median(np.hypot(d[:, 0], d[:, 1])))
        correlation.append(np.corrcoef(motion[visible].ravel(), d.ravel())[0,1])
    idx = np.argsort(-np.array(speed), kind="stable")
    if correlation[idx[1]] > correlation[idx[0]]:
        idx[:2] = idx[[1,0]]
    check(np.array_equal(idx, expected["indices"]) and np.array_equal(idx[:2], expected["order"])
          and np.allclose(correlation, expected["correlation"], rtol=0., atol=1.e-12)
          and np.allclose(speed, expected["motion"], rtol=0., atol=1.e-12), "Unstable role selection")


def verify_block(args: tuple) -> tuple:
    key, signature, measured, colors = args
    x = run.image_block(key, signature)
    predicted = data.clips.load(run.CACHE/(key+".npy"), measured)
    y = np.stack([reference(v, colors) for v in x.reshape(-1, 224, 224, 3)]).reshape(len(x), 11, 3, 9)
    check(predicted.shape == y.shape and np.array_equal(predicted[..., 7:], y[..., 7:]),
          "Inconsistent coverage")
    delta = float(abs(predicted-y).max())
    check(delta <= 1.e-10, "Spatial or direction mismatch")
    return key, delta


def probe(x: np.ndarray, y: np.ndarray, valid: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Linear probe with intercept, never exposed as policy input."""
    n = x.shape[2]
    features = np.column_stack([x[valid].reshape(-1, n), np.ones(int(valid.sum()))])
    check(len(features) > n+1, "Insufficient probe coverage")
    w = np.linalg.lstsq(features, y[valid], rcond=None)[0]
    return test @ w[:-1]+w[-1]


def axes(truth: np.ndarray) -> np.ndarray:
    return np.dstack([truth[:, :, :4], np.cos(truth[:, :, 4]), np.sin(truth[:, :, 4])])


def errors(prediction: np.ndarray, target: np.ndarray, valid: np.ndarray) -> dict:
    d = target-prediction
    angle = np.arctan2(prediction[..., 5], prediction[..., 4])
    desired = np.arctan2(target[..., 5], target[..., 4])
    yaw = abs(np.arctan2(np.sin(angle-desired), np.cos(angle-desired)))*180/np.pi
    position = np.linalg.norm(d[..., :4], axis=2)
    return dict(pusher=np.linalg.norm(d[..., :2], axis=2), object=np.linalg.norm(d[..., 2:4], axis=2),
                yaw=yaw, position=position, joint=((position < 20.) & (yaw < 20.) & valid.all(2)))


def summarize(values: dict, visible: np.ndarray, ids: list[int]) -> dict:
    mask = visible[:, ids]
    score = dict(frames=int(np.prod(mask.shape[:2])), coverage=mask.mean((0,1)).tolist(),
                 joint=float(values["joint"][:, ids].mean()))
    for i, name in enumerate(("pusher", "object", "yaw", "position")):
        subset = mask[:, :, i] if i < 3 else mask[:, :, :2].all(2)
        v = values[name][:, ids][subset]
        check(len(v)>0 and np.isfinite(v).all(), "Empty or invalid score")
        score[name] = dict(n=len(v), mean=float(v.mean()), q50=float(np.median(v)),
                           q90=float(np.quantile(v,.90)))
    return score


def evaluate(x: np.ndarray, support: np.ndarray, y: np.ndarray, held: np.ndarray) -> tuple:
    truth, target = axes(support), axes(held)
    samples, reports = {}, {}
    for mode in ("moving", "marker"):
        estimates, coverage = [], []
        for idx, section in ((0, slice(0,2)), (1,slice(2,4)), (1,slice(4,6))):
            if mode == "marker" and idx:
                slot, sub, flag = 2, slice(0,9), 7
            else:
                direction = section.start == 4
                slot, sub, flag = idx, slice(4,6) if direction else slice(0,2), 8 if direction else 7
            estimates.append(probe(x[:, :, slot, sub], truth[:, :, section], x[:, :, slot, flag]>0,
                                   y[:, :, slot, sub]))
            coverage.append(y[:, :, slot, flag] > 0)
        valid = np.stack(coverage, axis=2)
        measured = errors(np.dstack(estimates), target, valid)
        samples[mode+"_mask"] = valid
        samples.update({mode+"_"+k:v for k,v in measured.items()})
        reports[mode] = {name:summarize(measured, valid, ids)
                         for name, ids in (("all", list(range(11))), ("t25", [5]), ("t50",[10]))}
    return samples, reports

def inventory() -> tuple[dict, dict, dict]:
    design, observed = (read(run.OUT/k) for k in ("design.json","measurements.json"))
    settings, samples = run.sources()
    check(design["source"] == run.versions() and observed["design"] == sha(run.OUT/"design.json")
          and set(observed["samples"]) == set(samples), "Different studies")
    return design["calibration"], samples, observed["samples"]


def split(part: str, measurements: dict, truth: dict) -> tuple:
    check(part in ("probe","evaluation"), "Training state access prohibited")
    keys = [k for k,_ in data.batches() if k.startswith(part+"-")]
    x = np.concatenate([data.clips.load(run.CACHE/(k+".npy"), measurements[k]) for k in keys])
    y = np.concatenate([data.clips.load(data.CACHE/"score"/(k+".npy"), truth[k]) for k in keys])
    check(x.shape == (data.PARTS[part],11,3,9) and y.shape == (len(x),11,7),
          "Wrong number of observations")
    return x, y


def audit(verify: bool, workers: int) -> None:
    plan, _ = run.sources()
    config, samples, calculated = inventory()
    check_palette(plan, samples, calculated, config)
    colors = np.asarray(config["colors"])[config["indices"]]
    inputs = [(k, x["pixels"], calculated[k], colors) for k,x in sorted(samples.items())]
    check(1 <= workers <= 8, "Worker count outside limits")
    deviations = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for k,d in pool.map(verify_block, inputs):
            deviations[k] = d
            print("Reconstructed regions", k, flush=True)
    truth = read(data.OUT/"score.json")
    check(truth["design"] == sha(data.OUT/"clips.json")
          and set(truth["states"]) == {k for k in samples if not k.startswith("fit-")},
          "Changed scoring groups")
    x, support = split("probe", calculated, truth["states"])
    y, held = split("evaluation", calculated, truth["states"])
    arrays, report = evaluate(x, support, y, held)
    mask = arrays["moving_joint"].astype(float)-arrays["marker_joint"].astype(float)
    rng = np.random.default_rng(38177)
    d = mask.mean(1)
    reps = d[rng.integers(0,len(d), (10000,len(d)))].mean(1)
    signatures = {k:data.clips.array(run.CACHE/"errors"/(k+".npy"), a, verify) for k,a in arrays.items()}
    check(inventory() == (config, samples, calculated), "Changed measurements during evaluation")
    result = dict(measurements=sha(run.OUT/"measurements.json"), truth=sha(data.OUT/"score.json"),
                  report=report, audit=deviations, signatures=signatures, origins=plan["windows"][-len(held):],
                  joint_difference=dict(mean=float(d.mean()), ci=np.quantile(reps,[.025,.975]).tolist()))
    data.clips.save(OUT, result, verify)
    print("Verified independent area and angle", len(deviations), len(held), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    audit(args.verify, args.workers)
