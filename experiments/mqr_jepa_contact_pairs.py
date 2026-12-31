"""One nominal JEPA trajectory for paired, recorded PushT contact paths."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_object_fit as baseline
from experiments import mqr_jepa_secant_images as images
from experiments.mqr_jepa_real_lewm import archive, seal
from mqr.jepa import region_masks as masks

inputs = images.initial
HOME = inputs.HOME
DB = HOME / "datasets/pusht_expert_train.h5"
ARMS = (0, 3, 4)
TIMES = (5, 15, 20, 25)


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    check(args.pilot>=0, "Positive pilot required")
    return args


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        path = baseline.CACHE / "response" / f"trial{pilot}"
        return path, path / "arrays"
    return baseline.OUT / "response", baseline.CACHE / "response"


def restrict(raw: np.ndarray, secants: np.ndarray) -> np.ndarray:
    """Keep ordinary training sources except those reserved for either paired check."""
    for v in (raw,secants):
        if v.ndim!=1 or v.dtype.kind not in "iu" or len(np.unique(v))!=len(v) or (v<0).any():
            raise ValueError("Need unique recording indices")
    return np.flatnonzero(~np.isin(raw,secants))


def sources(pilot: int) -> tuple:
    cfg, records, book, root, observations, traced = images.context(
        SimpleNamespace(task="pusht",pilot=0,nvidia=False))
    settings, _ = baseline.motion.rgb.inputs()
    raw = baseline.tape.data.OUT / "clips.json"
    manifest = read(raw)
    ids = np.array(manifest["windows"])[:,0]
    paired = np.asarray(cfg["origins"])[:,0]
    keep = restrict(ids[:4075],paired[960:])
    check(len(keep)==3122 and len(ids)==4827 and len(paired)==1920
          and not np.intersect1d(ids[-371:],paired).size
          and manifest["splits"]==dict(fit=4075,probe=381,evaluation=371)
          and cfg["arms"]==list(inputs.ARMS) and cfg["amplitude"]==.12
          and tuple(images.physics.HORIZONS)==TIMES and
          signed(root/"audit.json")["submitted"]==sha(root/"submitted.json"),"Invalid source correspondence")
    parts = inputs.batches(False)
    if pilot:
        parts = parts[:1]
    files = (Path(__file__),Path(inputs.__file__),Path(images.__file__),Path(masks.__file__),
             ROOT/"mqr/jepa/motion_regions.py",ROOT/"analysis/mqr_jepa_region_union.py",
             ROOT/"analysis/mqr_jepa_contact_pairs.py",ROOT/"test_mqr_jepa_contact_pairs.py",
             ROOT/"analysis/mqr_jepa_contact_pairs_protocol.md")
    selection = {k:dict(weight=w,origins=cfg["origins"][s]) for k,w,s in parts}
    design = dict(pilot=pilot,source=sha(root/"audit.json"),ordinary=sha(raw),
                  support=keep.tolist(),arms=list(ARMS),times=list(TIMES),partition=selection,
                  colors=settings["colors"],files={str(f.relative_to(ROOT)):sha(f) for f in files})
    return design,records,book,observations,traced


def visible(rows: np.ndarray, available: np.ndarray, engine) -> np.ndarray:
    """Return [B,3,4,2,9] readings, leaving unavailable images untouched."""
    if (rows.shape!=(*available.shape,224,224,3) or rows.dtype!=np.uint8
            or available.dtype!=np.bool_ or available.ndim!=3 or available.shape[1:]!=(3,4)
            or not (available[:,:,:-1] | ~available[:,:,1:]).all()):
        raise ValueError("Malformed camera sequence")
    out = np.zeros((*available.shape,2,9),np.float64)
    if available.any():
        out[available] = masks.extract(engine,rows[available,None],"union")[:,0,:2]
    return out


def load_data(inputs_book: tuple, key: str, db) -> tuple:
    """No alternate JEPA paths, goal coordinates or unexecuted states go into the learner."""
    design, records, book, observations, traced = inputs_book
    assigned = design["partition"][key]
    description = book["batches"][key]
    n = len(assigned["origins"])
    p = inputs.load(records,key,description)
    _, photos, valid = images.photos(observations,key,traced["batches"][key])
    x, _, past = inputs.visible(db,assigned["origins"],2)
    check(digest(x)==description["log"]["pixels"] and np.array_equal(past,p["history"]) and
          np.array_equal(p["commands"][:,3,20:],p["commands"][:,4,20:]) and
          p["paths"].shape==(n,5,5,192),"Incorrect initial image or path")
    allowed = dict(last=past[:,-1],actions=p["commands"][:,ARMS],start=p["start"],
                   nominal=p["paths"][:,0],present=valid[:,ARMS])
    return x,photos[:,ARMS],allowed


def main() -> None:
    import cv2
    cv2.setNumThreads(1)
    args = options()
    root,cache = paths(args.pilot)
    data = sources(args.pilot)
    design = data[0]
    seal(root/"design.json",design,False)
    engine = masks.Segmenter(np.array(design["colors"]))
    records = {}
    with h5py.File(DB,"r",swmr=True,rdcc_nbytes=64*2**20) as f:
        for i,key in enumerate(design["partition"]):
            x,photos,item = load_data(data,key,f)
            item["initial"] = masks.extract(engine,x[:,None],"union")[:,0,:2]
            item["observed"] = visible(photos,item["present"],engine)
            records[key] = archive.retain(cache/(key+".npz"),item,args.verify)
            if (i+1)%10==0 or len(records)==len(design["partition"]):
                print("Recorded paired contact inputs",i+1,flush=True)
    check(design==sources(args.pilot)[0],"Different parameters at submission")
    seal(root/"submitted.json",dict(design=sha(root/"design.json"),records=records),args.verify)


if __name__=="__main__":
    main()
