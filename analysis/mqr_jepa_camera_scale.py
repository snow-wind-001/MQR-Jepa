"""Independent prefix calibration, same-window neighbors and paired UR5 label scores."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_protected_recording as frozen
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_camera_scale as run

camera, sha = frozen.camera, run.sha
METHODS = ("raw", "reference", "raw_ac", "reference_ac", "reference_dc", "contrast", "support")
PAIRS = (("support","reference"), ("support","raw"), ("online","support"), ("support_z","z"),
         ("support_z","support"), ("support_z","raw_z"), ("support_z","reference_z"))


def calibrate(x: np.ndarray, record: dict) -> tuple:
    """Recompute from the complete earlier prefix. No incremental moment implementation."""
    stats = run.clips.spatial.ImageScale.fit(x)
    centered = x.astype(float)-stats.center
    expected = (stats.center, stats.denominator, np.sum(centered**2,axis=0))
    check(x.ndim==2 and x.shape[1]==192 and np.array_equal(record["n"],[len(x)])
          and all(record[k].shape==(192,) and np.isfinite(record[k]).all()
                  and np.max(np.abs(record[k]-v))<1.e-10
                  for k,v in zip(("center","denominator","m2"), expected, strict=True)),
          "Statistics were not determined by the completed prefix")
    return stats.center,stats.denominator


def loadings(x: np.ndarray) -> dict:
    """Total variance and first-eigenvector energy in DC axes and spatial frequency bands."""
    check(x.ndim==2 and x.shape[1]%192==0 and len(x)>1 and np.isfinite(x).all(), "Invalid codes")
    cov = x.T @ x
    values, vectors = np.linalg.eigh(cov)
    check(values[-1]>0., "Degenerate leading vector")
    diagonal = np.diag(cov)/np.trace(cov)
    principal = vectors[:,-1]**2
    frequency = np.tile(np.add.outer(np.arange(8)**2,np.arange(8)**2).ravel(), x.shape[1]//64)
    def groups(mass):
        bands = {str(k):float(mass[frequency==k].sum()) for k in np.unique(frequency)}
        check(abs(sum(bands.values())-1.)<1.e-10,"Unaccounted frequency energy")
        return dict(dc=mass[::64].tolist(), spatial_frequency=bands)
    return dict(total=groups(diagonal), leading=groups(principal),
                eigen_gap=float((values[-1]-values[-2])/values[-1]))


def spectrum(features: np.ndarray, ids: np.ndarray, dct: bool) -> dict:
    a = camera.spectra(features, ids, False)
    if dct:
        within = features.copy()
        for e in np.unique(ids):
            within[ids==e] -= within[ids==e].mean(0)
        for name, values in (("global",features-features.mean(0)),("within",within)):
            a[name]["loadings"] = loadings(values)
    return a


def prefix(table: dict, source: dict, idx: np.ndarray) -> tuple:
    return camera.unique_representation(table["raw"][idx],source["frames"][idx],source["starts"][idx])


def online(table: dict, source: dict, load) -> tuple:
    """Reproduce the 14 active metrics and the unscored final update."""
    ep, frames, code = source["starts"][:,0], source["frames"], table["raw"]
    reports, rows = {}, []
    for e in range(80,137,4):
        front = ep<e
        check(not np.intersect1d(frames[front], frames[~front]).size, "Same video frame crossed a boundary")
        stats = load(str(e) if e<136 else "final")
        mean, denom = calibrate(prefix(table, source, front)[0], stats)
        if e==80:
            first = (mean,denom)
        if e==136:
            check(set(stats)=={"center","denominator","m2","n"}, "Last unscored update used for ranking")
            break
        sl = np.flatnonzero((ep>=e)&(ep<e+4))
        check(np.array_equal(sl,stats["ids"]) and len(sl)>0,"Misordered query rows")
        combined = np.vstack((code[:558], code[sl])).astype(float)
        computed = camera.matches((combined-mean)/denom)
        check(np.array_equal(computed, stats["neighbors"]), "Different online neighbors")
        rows.append(computed)
        x, labels = prefix(table,source,sl)
        reports[str(e)] = dict(n=int(stats["n"][0]), length=len(sl),
                               spectral=spectrum((x-mean)/denom,labels,True))
    return first, np.concatenate(rows), reports


def labels(idx: np.ndarray, source: dict) -> dict:
    pos = source["score_state"]
    targets = dict(position=pos[:,5],displacement=pos[:,10]-pos[:,5],command=source["raw"][:,25:])
    result = {}
    for j, view in enumerate(camera.VIEW):
        for name, y in targets.items():
            if (name=="position")==bool(j==0):
                result[view+"_"+name] = camera.trial(y,idx[:,j],source["starts"][:,0],j==0)[1]
    return result


def score(rows: dict, original: np.ndarray) -> dict:
    result = {}
    for name, data in rows.items():
        check(data.shape==(56,3) and np.isfinite(data).all(), "Missing per-episode outcomes")
        def ratio(t):
            return float(data[t,0].sum()/data[t,1].sum())
        result[name] = dict(relative=ratio(slice(None)), original_test=ratio(original),
                            better=int((data[:,0]<data[:,1]).sum()), neighbors=float(data[:,2].mean()))
    return result


def paired(rows: dict, original: np.ndarray) -> dict:
    rng = np.random.default_rng(run.SEED)
    draws = rng.integers(0,56,size=(10000,56))
    result = {}
    for left,right in PAIRS:
        x,y = (rows[k][run.PRIMARY] for k in (left,right))
        check(np.allclose(x[:,1], y[:,1], rtol=0., atol=1.e-14) and (y[:,1]>0).all(),
              "Inconsistent zero command")
        diff, ref = x[:,0]-y[:,0], y[:,1]
        summary = dict(relative_delta=float(diff.sum()/ref.sum()), improved=int(np.sum(diff<0)),
                       worse=int(np.sum(diff>0)), equal=int(np.sum(diff==0)),
                       original_test=float(diff[original].sum()/ref[original].sum()))
        if left!="online":
            samples = diff[draws].sum(1)/ref[draws].sum(1)
            summary["conditional_interval"] = np.quantile(samples,[.025,.975]).tolist()
        else:
            summary["batch_delta"] = (diff.reshape(14,4).sum(1)/ref.reshape(14,4).sum(1)).tolist()
        result[left+"_minus_"+right] = summary
    return result


def evaluate(view: str, signed: dict, receipts: dict, reference: dict, original: np.ndarray) -> dict:
    table = run.frozen.inputs(signed,view)
    source = run.clips.corpus(view)
    check(all(np.array_equal(table[k],source[k]) for k in ("starts","frames")) and
          set(receipts)=={"fixed","final", *(str(x) for x in range(80,136,4))}, "Different video records")
    def load(k):
        return run.store.retrieve(run.CACHE/view/(k+".npz"),receipts[k])
    (mean,denom), stream, batches = online(table,source,load)
    fixed = load("fixed")
    x, c = table["raw"].astype(float),table["reference"].astype(float)
    ac = np.arange(192)%64!=0
    spatial = x*ac
    length = np.sqrt(np.sum(spatial**2,axis=2,keepdims=True))
    values = dict(raw=x,reference=c,raw_ac=spatial,reference_ac=c*ac,reference_dc=c*(~ac),
                  contrast=spatial/np.where(length==0.,1.,length), support=(x-mean)/denom)
    check(np.array_equal(stream[:batches["80"]["length"]],fixed["support"][:batches["80"]["length"]]),
          "First online batch must use support scale")
    spectra, positions = {}, {}
    def measure(name, code, dct):
        check(np.array_equal(camera.matches(code),fixed[name]), "Different five neighbors in "+name)
        vec,ids = camera.unique_representation(code[558:], source["frames"][558:], source["starts"][558:])
        spectra[name] = spectrum(vec, ids, dct)
        positions[name] = fixed[name]
    for name in METHODS:
        measure(name,values[name],True)
    check(np.array_equal(camera.matches((x-mean)*.5),fixed["raw"]), "Common positive scale changed retrieval")
    def balance(name, v):
        support = camera.unique_representation(v[:558], source["frames"][:558], source["starts"][:558])[0]
        length = np.sqrt(np.var(support, axis=0).sum())
        check(fixed["norm_"+name].shape == (1,) and abs(length-fixed["norm_"+name][0])<1.e-10,
              "Different support channel energy")
        return (v.astype(float)-support.mean(0))/length
    active = {k:balance(k,values[k]) for k in ("raw","reference","support")}
    for w in TRAIN:
        weight = str(w)
        z = source[weight].astype(float)
        measure("z_"+weight,z,False)
        zn = balance(weight,z)
        for kind, matrix in active.items():
            measure(kind+"_z_"+weight,np.concatenate((matrix,zn),axis=2),False)
    check(set(fixed)==set(positions)|{"norm_"+s for s in (*active,*map(str,TRAIN))},
          "Unknown camera condition")
    for j,k in enumerate(run.clips.KINDS):
        check(np.array_equal(table["closest"][j],positions[k if j<2 else "z_"+k]),
              "Previous test not reproduced")
    positions["online"] = stream
    details = {k:labels(v,source) for k,v in positions.items()}
    for j,k in enumerate(run.clips.KINDS):
        check(all(np.array_equal(d,reference["per_episode"][k][name])
                  for name,d in details[k if j<2 else "z_"+k].items()), "Old outcome changed")
    for k in run.BRANCHES:
        details[k] = {name:np.mean([details[k+"_"+str(w)][name] for w in TRAIN],axis=0)
                      for name in details["raw"]}
    return dict(spectra=spectra,batches=batches,paired=paired(details,original),
                metrics={k:score(v,original) for k,v in details.items()},
                per_episode={k:{name:d.tolist() for name,d in v.items()} for k,v in details.items()})


def audit(verify: bool) -> None:
    source = run.frozen.recording()
    path = run.OUT/"submitted.json"
    record = run.frozen.fit.rgb.verified(path)
    config = read(run.OUT/"design.json")
    check(record["design"]==sha(run.OUT/"design.json") and config==run.design(config["gpu"])
          and set(record["views"])==set(run.clips.VIEWS), "Unbound camera run")
    original = frozen.source_test()
    check(len(original)==len(set(original))==14 and min(original)>=0 and max(original)<56,
          "Invalid mapping to original test")
    previous = read(run.clips.OUT/"scores.json")["views"]
    result = {}
    for view in run.clips.VIEWS:
        result[view] = evaluate(view,source,record["views"][view],previous[view],original)
        print("Checked camera calibration",view,len(result[view]["batches"]),flush=True)
    check(record==read(path) and config==run.design(config["gpu"]), "Changed inputs")
    run.sim.write(run.OUT/"scores.json", dict(submitted=sha(path),views=result), verify)
    print("Verified camera calibration and independent labels",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    audit(p.parse_args().verify)
