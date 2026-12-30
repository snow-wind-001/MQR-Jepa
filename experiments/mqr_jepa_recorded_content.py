"""Measure visibility and retrieve with frozen image representations on archived UR5 videos."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_real_pusht as prior
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_protected_forecasts as baseline
from experiments import mqr_jepa_secant_physics as sim
from mqr.jepa import marker_response as marker
from mqr.jepa import visual_content as spatial

data,assets = prior.data,prior.assets
sha,fit = baseline.sha,baseline.storage
OUT = data.DEFAULT_RESULTS/"content"
CACHE = data.DEFAULT_DIR/"content"
VIEWS = tuple(assets.VIEWS)
KINDS = ("raw","reference",*(str(k) for k in TRAIN))
VISIBILITY = ("contrast","area","compact","consistent","moved","aligned")
LOCK = "f8801bf47046b3c0997d48275a02340fc4b52b84deb26f64d2cecaf01f45b452"


def design() -> dict:
    select = data.DEFAULT_RESULTS/"selection.json"
    check(sha(select)==LOCK,"Unexpected previously used video split")
    files = [Path(__file__),Path(prior.__file__),Path(data.__file__),Path(assets.__file__),
             Path(marker.__file__),Path(spatial.__file__),Path(baseline.__file__),
             Path(baseline.fit.proof.__file__),Path(baseline.fit.proof.theory.__file__),
             ROOT/"test_mqr_jepa_recorded_content.py",ROOT/"analysis/mqr_jepa_recorded_content.py",
             ROOT/"analysis/mqr_jepa_recorded_content_protocol.md",ROOT/"analysis/mqr_jepa_marker_response.py",
             baseline.fit.inputs.OUT/"references.json"]
    files += [data.DEFAULT_DIR/f"{s}-{v}-s{w}.json" for s in data.SPLITS for v in VIEWS for w in TRAIN]
    return dict(code={str(k.relative_to(ROOT)):sha(k) for k in files},selection=LOCK,
                revision=assets.REVISION,methods=list(KINDS),stages=list(VISIBILITY),neighbors=5)


def corpus(view: str) -> dict:
    """Verify the common window indices, original action units and published latent files."""
    parts = []
    public = {str(s):[] for s in TRAIN}
    for split in data.SPLITS:
        original = data.inputs(assets.BASE,split)
        parts.append(original)
        for seed in TRAIN:
            header = read(data.DEFAULT_DIR/f"{split}-{view}-s{seed}.json")
            record = prior.load_checked(data.e1.DEFAULT_HOME,data.DEFAULT_DIR,split,view,seed,
                                        header["physical_gpu"],original,LOCK)
            public[str(seed)].append(record["z"])
    shared = {k:np.concatenate([part[k] for part in parts]) for k in ("starts","raw","frames","score_state")}
    shared.update({k:np.concatenate(values) for k,values in public.items()})
    check(len(shared["starts"])==909 and np.all(shared["starts"][:558,0]<80)
          and np.all(shared["starts"][558:,0]>=80),"Changed train/evaluation boundary")
    return shared


def decoded(view: str, frames: np.ndarray) -> tuple:
    """One pass per video, matching every RGB chunk to the original release-input digests."""
    video = assets.VIEWS[view]
    path = assets.BASE/video
    assets.verify(path,video)
    rows,index = np.unique(frames.reshape(-1),return_inverse=True)
    pictures = data.decode(path,rows)
    offset = 0
    for split,n in data.COUNTS.items():
        ids = np.unique(frames[offset:offset+n])
        ids = np.searchsorted(rows,ids)
        actual = [digest(pictures[ids[i:i+data.BATCH]]) for i in range(0,len(ids),data.BATCH)]
        check(all(read(data.DEFAULT_DIR/f"{split}-{view}-s{s}.json")["rgb"]==actual for s in TRAIN),
              "Camera decode mismatch")
        offset += n
    check(offset==len(frames),"Missing video segment")
    return pictures,index.reshape(frames.shape)


def motion(table: dict) -> np.ndarray:
    """Physical two-axis history, no subsequent command. Windows begin every 25 frames."""
    prev = np.zeros((len(table["starts"]),2))
    take = np.flatnonzero(table["starts"][:,1]>0)
    current = table["starts"][take]
    check(np.array_equal(current-table["starts"][take-1],np.tile([0,25],(len(take),1))),
          "Missing preceding history")
    prev[take] = table["raw"][take-1,24]
    u = table["raw"][:,:25]
    return u.sum(1)+.25*(prev-u[:,-1])


def gates(key: np.ndarray, impulse: np.ndarray) -> np.ndarray:
    """Cumulative prerequisites only. No correction, execution or robot contact."""
    import torch
    if key.shape!=(len(impulse),3,8) or not np.isfinite(key).all() or not np.isfinite(impulse).all():
        raise ValueError("Invalid marker records")
    area,peak,spread = key[:,:,2:5].transpose(2,0,1)
    joint = marker.compatible(torch.from_numpy(key)).numpy()
    displacement = key[:,2,:2]-key[:,0,:2]
    distance = np.linalg.norm(displacement,axis=1)
    size = np.linalg.norm(impulse,axis=1)
    values = np.column_stack(((peak>=64).all(1),((area>=16)&(area<=2048)).all(1),
                              (area>=.65*2*np.pi*(spread+1/6)).all(1),joint,
                              distance>=np.sqrt(area.max(1)/np.pi),
                              (size>1.e-6)&((impulse*displacement).sum(1)>=np.sqrt(.75)*size*distance)))
    return np.logical_and.accumulate(values,axis=1)


def indices(x: np.ndarray) -> np.ndarray:
    """Last 351 queries look up the closest five of the preceding 558 windows."""
    from scipy.spatial.distance import cdist
    if x.ndim!=3 or x.shape[:2]!=(909,11) or not np.isfinite(x).all():
        raise ValueError("Expected the complete frame sequence")
    start,end = x[:,5].astype(float),x[:,10].astype(float)
    result = []
    for values in (start,end-start,np.concatenate((start,end),1)):
        distances = cdist(values[558:],values[:558],metric="sqeuclidean")
        result.append(np.argsort(distances,kind="stable")[:,:5])
    return np.stack(result,1)


def view_arrays(view: str, scale: dict) -> dict:
    table = corpus(view)
    pictures,index = decoded(view,table["frames"])
    codes,tracking = [],[]
    for i in range(0,len(pictures),64):
        pixels = pictures[i:i+64]
        codes.append(spatial.image_code(pixels))
        tracking.append(marker.detect(pixels))
    features = dict(raw=np.concatenate(codes)[index])
    standard = spatial.ImageScale(**scale)
    features["reference"] = standard.transform(features["raw"])
    features.update({str(w):table[str(w)] for w in TRAIN})
    marks = np.concatenate(tracking)[index[:,[0,10,5]]]
    # Only support indices, no pose, motion or imitation labels are looked up here.
    return dict(starts=table["starts"],frames=table["frames"],markers=marks,mask=gates(marks,motion(table)),
                raw=features["raw"],reference=features["reference"],
                closest=np.stack([indices(features[k]) for k in KINDS]))


def submit(verify: bool) -> None:
    config = design()
    sim.save(OUT/"design.json",config,verify)
    scale = baseline.normalization()
    result = {}
    for view in VIEWS:
        arrays = view_arrays(view,scale)
        result[view] = fit.retain(CACHE/(view+".npz"),arrays,verify)
        print("Submitted real camera content",view,len(arrays["starts"]),flush=True)
    check(config==design(),"Source changed")
    sim.write(OUT/"submitted.json",dict(design=sha(OUT/"design.json"),views=result),verify)
    print("Verified both offline views",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true")
    submit(p.parse_args().verify)
