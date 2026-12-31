"""Check action symmetry, support isolation and recorded PushT scene measurements."""
from __future__ import annotations

from pathlib import Path
import sys
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_region_union as reference
from analysis import mqr_jepa_object_reference as geometry
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_contact_pairs as run


def time_checks(u: np.ndarray, scale: np.ndarray) -> tuple[float,float]:
    """Check the equal summed requests separately from the equal last command."""
    if u.ndim!=4 or u.shape[1:]!=(3,25,2) or not np.isfinite(u).all() or scale.shape!=(2,):
        raise ValueError("Three finite paths per eligible start")
    x = u.astype(float)
    diffs = np.diff(x[:,1:],axis=1)[:,0]
    mean = x[:,1:].mean(1)
    d = (x[:,1]-x[:,2])/(2.*scale)
    norm = np.linalg.norm(d[:,:20],axis=-1)
    zero, mid = float(abs(diffs[:,:20].sum(1)).max()),float(abs(mean-x[:,0]).max())
    check(zero<2.e-6 and mid<1.e-6 and np.allclose(norm,.12,atol=1.e-6,rtol=0.)
          and np.max(abs(np.ptp(d[:,:20].reshape(-1,4,5,2),axis=2)))<2.e-6
          and np.array_equal(x[:,1,20:],x[:,2,20:]) and np.array_equal(x[:,0,20:],x[:,2,20:]),
          "Changed waveform or units")
    return zero,mid


def measurements(frames: np.ndarray, colors: np.ndarray) -> np.ndarray:
    return np.array([[reference.moments(z) for z in reference.visual(frame,colors[:2],"union")]
                     for frame in frames]).reshape(-1,2,9)


def main() -> None:
    args = run.options()
    root,cache = run.paths(args.pilot)
    design,source,inputs,raw,physical = run.sources(args.pilot)
    report = signed(root/"submitted.json")
    check(read(root/"design.json")==design and sha(root/"design.json")==report["design"]
          and set(report["records"])==set(design["partition"]),"Missing contact submissions")
    cfg = read(run.inputs.roots("pusht",0)[0]/"design.json")
    all_origins = np.array(cfg["origins"])
    blocked = set(all_origins[960:,0])
    full = read(run.baseline.tape.data.OUT/"clips.json")["windows"]
    keep = [j for j,(e,t) in enumerate(full[:4075]) if e not in blocked]
    check(keep==design["support"] and len(keep)==3122, "Ordinary support overlaps outer data")
    counts,errors,origin = {},[],[]
    colors = np.array(design["colors"])
    with h5py.File(run.DB,"r",swmr=True) as f:
        for j,(key,w,indices) in enumerate(run.inputs.batches(False)):
            if args.pilot and j:
                break
            group = design["partition"][key]
            check(group["weight"]==w and group["origins"]==cfg["origins"][indices],
                  "Mismatched recording indices")
            origin.extend(group["origins"])
            item = run.archive.retrieve(cache/(key+".npz"),report["records"][key])
            rows = all_origins[indices]
            pixels = np.stack([f["pixels"][int(f["ep_offset"][e])+t] for e,t in rows])
            x = run.inputs.load(source,key,inputs["batches"][key])
            check(digest(pixels)==inputs["batches"][key]["log"]["pixels"]
                  and np.array_equal(item["last"],x["history"][:,4])
                  and np.array_equal(item["start"],x["start"])
                  and np.array_equal(item["nominal"],x["paths"][:,0])
                  and np.array_equal(item["actions"],x["commands"][:,[0,3,4]]),
                  "The nominal query must be shared")
            a,b = time_checks(item["actions"],np.asarray(cfg["scale"])[1])
            _,frames,present = run.images.photos(raw,key,physical["batches"][key])
            photos,visible = frames[:,[0,3,4]],present[:,[0,3,4]]
            observed = item["observed"]
            check(np.array_equal(visible,item["present"]) and not observed[~visible].any(),
                  "Post-stop frames included")
            actual = np.concatenate((item["initial"],observed[visible]))
            expected = measurements(np.concatenate((pixels,photos[visible])),colors)
            error = float(np.max(abs(actual-expected)))
            check(error<1.e-10,"Independent moment reconstruction failed")
            ok = geometry.valid(item["initial"])[:,None,None] & geometry.valid(observed,False) & visible
            mask = ok[:,1]&ok[:,2]
            counts[key] = dict(present=visible.sum(0).tolist(),available=ok.sum(0).tolist(),
                               pairs=mask.sum(0).tolist())
            errors.append((a,b,error))
            if (j+1)%10==0 or len(counts)==len(design["partition"]):
                print("Checked paired paths and observations",len(counts),flush=True)
    check(len({e for e,t in origin})==len(origin)==(16 if args.pilot else 1920),"Repeated episode")
    run.seal(root/"audit.json",dict(submitted=sha(root/"submitted.json"),support=len(keep),
             maxima=np.max(errors,axis=0).tolist(),counts=counts),args.verify)


if __name__=="__main__":
    main()
