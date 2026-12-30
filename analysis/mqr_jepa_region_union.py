"""Independent measurements retaining all large parts of the same colored object."""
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
from analysis import mqr_jepa_region as original
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_region_union as run

data, sha = run.data, run.sha
OUT = run.OUT/"readout.json"


def mask(values: np.ndarray, grouping: str = "union") -> np.ndarray:
    """Select components by pixel count. Label indices follow raster scan order."""
    labels, n = ndimage.label(values, structure=np.ones((3,3)))
    if n == 0:
        return np.zeros_like(values, dtype=bool)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    if grouping == "single":
        return (labels == counts.argmax()) & (counts.max() >= 12)
    check(grouping == "union", "Unknown component rule")
    needed = max(12, int(np.ceil(counts.max()/8.)))
    return counts[labels] >= needed


def moments(binary: np.ndarray) -> np.ndarray:
    y, x = np.nonzero(binary)
    if len(x) < 12:
        return np.zeros(9)
    xc, yc = x.mean(), y.mean()
    x, y = x-xc, y-yc
    r = np.sqrt(np.mean(x**2+y**2))
    a, b = np.mean(x*x-y*y)/(r*r), np.mean(2*x*y)/(r*r)
    c, d = np.mean(x**3-3*x*y*y)/r**3, np.mean(3*x*x*y-y**3)/r**3
    u, v = a*c+b*d, a*d-b*c
    norm = float(np.sqrt(u*u+v*v))
    good = norm >= .02
    return np.array([xc, yc, len(x), r, u/norm if good else 0., v/norm if good else 0.,
                     norm, 1., float(good)])


def visual(frame: np.ndarray, colors: np.ndarray, grouping: str) -> np.ndarray:
    x, y, z = (v.astype(np.int32)*2 for v in np.moveaxis(frame, -1, 0))
    return np.stack([mask((x-a)**2+(y-b)**2+(z-c)**2 < 3136, grouping)
                     for a,b,c in (colors*2).astype(np.int32)])


def verify_block(task: tuple) -> tuple:
    key, signature, measured, colors = task
    x = run.rgb.image_block(key, signature)
    stored = data.clips.load(run.CACHE/(key+".npy"), measured)
    rebuilt = np.stack([np.stack([moments(m) for m in visual(image, colors, "union")])
                        for image in x.reshape(-1,224,224,3)]).reshape(len(x),11,3,9)
    delta = float(np.abs(stored-rebuilt).max())
    check(delta < 1.e-10 and np.array_equal(stored[..., 7:], rebuilt[..., 7:]), "Spatial difference")
    return key, delta


def split(part: str, records: dict) -> np.ndarray:
    keys = [k for k,_ in data.batches() if k.startswith(part+"-")]
    check(len(keys) > 0, "Unknown partition")
    return np.concatenate([data.clips.load(run.CACHE/(k+".npy"), records[k]) for k in keys])


def translate(x: np.ndarray, support: np.ndarray, y: np.ndarray) -> tuple:
    """Allow the physical center to have an orientation-dependent offset in the image plane."""
    source = original.axes(support)
    a, b = x[:, :, 1], y[:, :, 1]
    valid = np.stack([y[:, :, 0, 7], b[:, :, 8], b[:, :, 8]], axis=-1).astype(bool)
    def position(v):
        return v[:, :, [0,1,4,5]]
    pusher = original.probe(x[:, :, 0, :2], source[:,:,:2], x[:, :, 0, 7]>0, y[:, :, 0, :2])
    obj = original.probe(position(a), source[:,:,2:4], a[:,:,8]>0, position(b))
    direction = original.probe(a[:,:,4:6], source[:,:,4:], a[:,:,8]>0, b[:,:,4:6])
    return np.dstack([pusher, obj, direction]), valid


def audit(verify: bool, workers: int) -> None:
    cfg, samples = run.inputs()
    path = run.OUT/"measurements.json"
    records = read(path)
    check(read(run.OUT/"design.json") == cfg and records["source"] == sha(run.OUT/"design.json")
          and set(records["samples"]) == set(samples) and 1 <= workers <= 8, "Wrong inputs")
    work = [(k,r["pixels"],records["samples"][k],np.asarray(cfg["colors"])) for k,r in sorted(samples.items())]
    checks = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for key, delta in pool.map(verify_block, work):
            checks[key] = delta
            print("Reconstructed region unions", key, flush=True)
    _, _, first = original.inventory()
    old = read(original.OUT)
    check(old["truth"] == sha(data.OUT/"score.json") and old["measurements"] == sha(run.rgb.OUT/"measurements.json"),
          "Changed state or prior")
    states = read(data.OUT/"score.json")["states"]
    training = original.split("probe", first, states)[1]
    held = original.split("evaluation", first, states)[1]
    x, y = (split(k,records["samples"]) for k in ("probe", "evaluation"))
    arrays, report = original.evaluate(x, training, y, held)
    extra, valid = translate(x, training, y)
    errors = original.errors(extra, original.axes(held), valid)
    report["orientation_offset"] = {k:original.summarize(errors, valid, t)
                                     for k,t in (("all",list(range(11))), ("t25",[5]), ("t50",[10]))}
    arrays.update({"offset_"+k:v for k,v in errors.items()})
    before = data.clips.load(run.rgb.CACHE/"errors/moving_joint.npy", old["signatures"]["moving_joint"])
    delta = (arrays["moving_joint"].astype(float)-before).mean(1)
    boots = delta[np.random.default_rng(38177).integers(len(delta), size=(10000,len(delta)))].mean(1)
    signatures = {k:data.clips.array(run.CACHE/"errors"/(k+".npy"), v, verify) for k,v in arrays.items()}
    result = dict(measurements=sha(path), truth=old["truth"], original=sha(original.OUT),
                  checks=checks, signatures=signatures, report=report, net=int(round(delta.sum()*11)),
                  mean=float(delta.mean()), interval=np.quantile(boots,[.025,.975]).tolist())
    data.clips.save(OUT, result, verify)
    print("Verified disconnected regions", len(checks), len(held), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    audit(args.verify, args.workers)
