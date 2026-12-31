"""Submit unlabeled real-camera support and prequential retrieval indices, before scoring."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_protected_recording as frozen
from mqr.jepa import camera_scale as scale

sha, clips, store, sim = frozen.sha, frozen.clips, frozen.storage, frozen.sim
OUT, CACHE = clips.OUT/"scale", clips.CACHE/"scale"
SINGLE = ("raw", "reference", "raw_ac", "reference_ac", "reference_dc", "contrast", "support")
BRANCHES = ("z", "raw_z", "reference_z", "support_z")
FUSED = ("raw", "reference", "support")
PRIMARY = "difference_command"
SEED = 192431
REFERENCE = "ceec72db237306fac7898d7a71ca4ee7011b61c6b0b8ce0a6a1e1ac07fe3b4a9"


def design(gpu: str) -> dict:
    check(sha(clips.OUT/"scores.json")==REFERENCE, "Different frozen reference")
    names = [Path(__file__), Path(frozen.__file__), Path(scale.__file__), Path(clips.__file__),
             ROOT/"test_mqr_jepa_camera_scale.py", ROOT/"analysis/mqr_jepa_camera_scale_protocol.md",
             ROOT/"analysis/mqr_jepa_camera_scale.py", ROOT/"analysis/mqr_jepa_protected_recording.py",
             ROOT/"analysis/mqr_jepa_recorded_content.py", frozen.origins.OUTPUT]
    names += [clips.OUT/(s+".json") for s in ("design", "scores", "submitted")]
    return dict(code={str(f.relative_to(ROOT)):sha(f) for f in names}, gpu=gpu,
                single=list(SINGLE), branches=list(BRANCHES), weights=list(TRAIN), views=list(clips.VIEWS),
                support=80, step=4, episodes=136, neighbors=5, primary=PRIMARY, bootstrap=SEED)


def recording() -> dict:
    """Authenticate the prior scores without parsing outcomes or loading the label-bearing arrays."""
    check(sha(clips.OUT/"scores.json")==REFERENCE
          and read(clips.OUT/"scores.verified.json")==dict(record=REFERENCE), "Unverified camera reference")
    record = frozen.fit.rgb.verified(clips.OUT/"submitted.json")
    check(record["design"]==sha(clips.OUT/"design.json")
          and clips.design()==read(clips.OUT/"design.json"), "Changed camera source")
    return record


def selected(path: Path, headers: dict, keys: tuple[str, ...]) -> dict:
    check(keys in (("starts","frames","raw","reference"), ("starts","frames","z")),
          "Only frozen visual codes and frame addresses are available")
    with np.load(path, allow_pickle=False) as archive:
        result = {k:archive[k] for k in keys}
    check(all(digest(v)==headers[k] for k,v in result.items()), "Changed camera arrays")
    return result


def camera(record: dict, view: str) -> dict:
    """Select visual inputs only. Avoid loading pose and command arrays from the original files."""
    result = selected(clips.CACHE/(view+".npz"),record["views"][view],
                      ("starts","frames","raw","reference"))
    check(result["raw"].shape == result["reference"].shape == (909,11,192)
          and result["frames"].shape == (909,11) and result["starts"].shape == (909,2)
          and np.array_equal(np.unique(result["starts"][:,0]), np.arange(136))
          and np.all(np.diff(result["starts"][:,0]) >= 0)
          and np.sum(result["starts"][:,0] < 80) == 558, "Incorrect video panel")
    for w in TRAIN:
        rows = []
        for split in clips.data.SPLITS:
            path = clips.data.DEFAULT_DIR / f"{split}-{view}-s{w}.npz"
            signature = read(path.with_suffix(".json"))["arrays"]
            current = selected(path,signature,("starts","frames","z"))
            sl = slice(sum(map(len, rows)), sum(map(len, rows))+len(current["z"]))
            check(all(np.array_equal(result[k][sl], current[k]) for k in ("starts", "frames")),
                  "Unmatched released representation")
            rows.append(current["z"])
        result[str(w)] = np.concatenate(rows)
    return result


def unique(code: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Collapse overlapping windows to one vector per physical video frame."""
    check(code.ndim == 3 and code.shape[:2]==frames.shape and code.shape[2]==192,
          "Unaligned camera rows")
    _, idx, inv = np.unique(frames.ravel(), return_index=True, return_inverse=True)
    flat = code.reshape(-1,192)
    values = flat[idx]
    check(len(values) and np.isfinite(values).all() and np.array_equal(values[inv],flat),
          "Conflicting observations of a frame")
    return values


def retrieve(support: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Current image, change, and concatenation. Ties use ascending support position."""
    check(len(support)==558 and len(query) and support.shape[1:]==query.shape[1:],
          "Neighbor set must contain only the original 558 windows")
    def codes(x):
        a,b = x[:,5].astype(float), x[:,10].astype(float)
        return a,b-a,np.concatenate((a,b),1)
    return np.stack([np.argsort(cdist(q,s,"sqeuclidean"),kind="stable")[:,:5]
                     for s,q in zip(codes(support),codes(query),strict=True)],1)


def snapshot(stat: scale.CameraMoments) -> dict:
    return dict(n=np.array([stat.count],np.int64), center=stat.mean.cpu().numpy().copy(),
                denominator=stat.scale().cpu().numpy(), m2=stat.m2.cpu().numpy().copy())


def encode(x: np.ndarray, record: dict) -> np.ndarray:
    return (x.astype(float)-record["center"])/record["denominator"]


def energy(x: np.ndarray, frames: np.ndarray, device: str) -> float:
    images = unique(x[:558], frames[:558])
    return float(scale.CameraMoments.start(torch.as_tensor(images, device=device, dtype=torch.float64)).energy())


def static(data: dict, start: dict, device: str) -> dict:
    raw, c = data["raw"], data["reference"]
    dc_s, ac_s = scale.dc_parts(torch.from_numpy(c))
    _, ac = scale.dc_parts(torch.from_numpy(raw))
    values = dict(raw=raw, reference=c, raw_ac=ac.numpy(), reference_ac=ac_s.numpy(),
                  reference_dc=dc_s.numpy(), contrast=scale.contrast(torch.from_numpy(raw)).numpy(),
                  support=encode(raw,start))
    def lookup(x):
        return retrieve(x[:558],x[558:])
    result = {k:lookup(values[k]) for k in SINGLE}
    norms = {k:energy(values[k],data["frames"],device) for k in FUSED}
    for w in TRAIN:
        label = str(w)
        z = data[label]
        norms[label] = energy(z,data["frames"],device)
        zn = z.astype(float)/norms[label]
        result["z_"+label] = lookup(z)
        for kind in FUSED:
            x = values[kind].astype(float)/norms[kind]
            result[kind+"_z_"+label] = lookup(np.concatenate((x,zn),axis=2))
    return {**result, **{"norm_"+k:np.array([v]) for k,v in norms.items()}}


def stream(data: dict, device: str, submit) -> tuple[dict,dict]:
    """A batch cannot change its metric until its indices have been durably submitted."""
    x, ep, frames = data["raw"], data["starts"][:,0], data["frames"]
    def part(indices):
        return torch.as_tensor(unique(x[indices],frames[indices]),device=device,dtype=torch.float64)

    stat = scale.CameraMoments.start(part(slice(558)))
    first = snapshot(stat)
    for e in range(80,136,4):
        ids = np.flatnonzero((ep>=e)&(ep<e+4))
        check(np.array_equal(np.unique(ep[ids]),np.arange(e,e+4)), "Out-of-order camera batch")
        before = snapshot(stat)
        idx = retrieve(encode(x[:558],before),encode(x[ids],before))
        submit(e, {**before, "ids":ids, "neighbors":idx})
        stat = stat.include(part(ids))
    return first, snapshot(stat)


@torch.inference_mode()
def run(verify: bool) -> None:
    gpu = store.bind()
    config, record = design(gpu), recording()
    sim.save(OUT/"design.json", config, verify)
    receipts = {}
    for view in clips.VIEWS:
        data = camera(record, view)
        submitted = {}
        def retain(k, values):
            submitted[str(k)] = store.retain(CACHE/view/(str(k)+".npz"), values, verify)
        start, end = stream(data, "cuda:0", retain)
        retain("final", end)
        retain("fixed", static(data, start, "cuda:0"))
        receipts[view] = submitted
        print("Submitted camera calibration", view, len(submitted), flush=True)
    check(config == design(gpu) and record == recording(), "Source changed")
    sim.write(OUT/"submitted.json", dict(design=sha(OUT/"design.json"), views=receipts),verify)
    print("Verified two camera streams", len(receipts), flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    run(p.parse_args().verify)
