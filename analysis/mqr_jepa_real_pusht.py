"""Locked episode-level evaluation of offline real PushT visual prediction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_features import spectrum
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_real_pusht as data
from experiments import mqr_jepa_real_motion as adapters
from experiments import mqr_jepa_real_pusht_assets as assets
from mqr.jepa.visual_motion import solve_ridge

VIEWS = tuple(assets.VIEWS)
TARGET = [6,8,10]
CANDIDATES = [4,6,8,10]
METRICS = ("mse","retrieval","predicted_energy","state_mse")
CONTROLS = ("context","hold","mean","shrink","image_jepa_command","image_command","motion_wide_quadratic",
            "plain_wide_ring","motion_wide_swap","motion_wide_pooled","motion_wide_free_midpoint",
            "motion_wide_masked","motion_wide_ring_wrong","motion_wide_free")
PRIMARY = "motion_wide_ring"


def sources() -> dict:
    files = ("analysis/mqr_jepa_real_pusht.py", "analysis/mqr_jepa_intact_features.py",
             "analysis/mqr_jepa_intact_audit.py", "experiments/mqr_jepa_real_motion.py",
             "analysis/mqr_jepa_real_motion_protocol.md", "analysis/mqr_jepa_real_readout_protocol.md",
             "mqr/jepa/visual_motion.py", "mqr/jepa/intact_history.py", "mqr/jepa/intact_frame.py")
    return {**data.dependencies(), **{p:e1.sha256_file(ROOT/p) for p in files}}


def prior_digests(directory: Path) -> dict:
    return {p.name:e1.sha256_file(p)
            for split in ("support","validation") for view in VIEWS for seed in TRAIN
            for p in (directory/f"{split}-{view}-s{seed}.json",)}


def selection(results: Path, directory: Path, candidate: str, reason: str) -> dict:
    validation = results/"validation.json"
    doc = read(validation)
    check(doc["split"] == "validation" and doc["sources"] == sources()
          and doc["prior"] == prior_digests(directory)
          and doc["episodes"] == list(range(80,104)), "Source changed or incomplete validation")
    check(candidate == PRIMARY and candidate in doc["macro"] and reason.strip(),
          "Invalid selection")
    return dict(primary=candidate, reason=reason, endpoint="mean within episode, view and weight, 25 steps",
                metric="mse", comparisons=list(CONTROLS), bootstrap=10000, permutation=99999,
                sources=doc["sources"], prior=doc["prior"], validation=e1.sha256_file(validation),
                episodes=list(range(104,136)), seed=38119, past_gate=history_gate(doc["views"]))


def require_selection(results: Path, directory: Path, expected: str | None) -> dict:
    path = results/"selection.json"
    check(expected is not None and path.is_file() and e1.sha256_file(path)==expected,
          "Missing or changed selection")
    spec = read(path)
    check(spec == selection(results, directory, spec["primary"], spec["reason"]),
          "Validation, protocol or source changed after selection")
    return spec


def load_checked(home: Path, directory: Path, split: str, view: str, seed: int, gpu: str,
                 original: dict, locked: str | None = None) -> dict:
    path = directory/f"{split}-{view}-s{seed}.npz"
    meta = read(path.with_suffix(".json"))
    check(meta["split"] == split and meta["view"] == view and meta["train_seed"] == seed
          and meta["physical_gpu"] == gpu and meta["revision"] == assets.REVISION
          and meta["selection"] == (locked if split=="test" else None)
          and meta["source"] == data.dependencies(), "Wrong provenance")
    manifest = read(home/"meta/e1_MANIFEST.json")
    pack = next(g for g in manifest["training_seeds"] if g["seed"] == seed)
    weight = next(v for v in pack["shards"] if v["task"] == "pusht")
    check(meta["weight_sha256"] == weight["sha256"] == e1.sha256_file(home/weight["path"])
          and meta["video_sha256"] == assets.FILES[assets.VIEWS[view]][1], "Wrong source assets")
    with np.load(path, allow_pickle=False) as f:
        a = {k:f[k] for k in f.files}
    check({k:digest(v) for k,v in a.items()} == meta["arrays"] and all(
          np.array_equal(a[k],v) for k,v in original.items()), "Forecast or original input changed")
    check(a["z"].shape == (data.COUNTS[split],11,192)
          and all(a[k].shape == (len(a["z"]),5,192) for k in ("cold","context","wrong","zero","one_step")),
          "Forecast shape")
    # Reconstruct the wrong physical commands and check they map to the same
    # blocks used in the frozen rolls, never leaving correct commands in MQR.
    ids = a["starts"][:,0]
    src = np.roll(np.arange(len(ids)), int(np.max(np.unique(ids,return_counts=True)[1])))
    for neg,u in data.negative_commands(a["actions"],a["statistics"],ids).items():
        raw = a["raw"].copy()
        raw[:,25:] = a["raw"][src,25:] if neg=="wrong" else 0.
        encoded = ((raw-a["statistics"][0])/a["statistics"][1]).reshape(u.shape)
        check(np.allclose(encoded, u, atol=1e-6, rtol=1e-6), "Wrong command mismatch")
        a[neg+"_raw"] = raw
    return a


def by_episode(x: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Equal weight per episode, even when many windows overlap."""
    check(len(ids)==len(x) and len(x)>0 and np.isfinite(x).all(), "Missing observations")
    return np.stack([x[ids==i].mean(0) for i in np.unique(ids)])


def retrieve(predictions: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Strict nearest future frame in a four-way same-recording set."""
    check(predictions.shape==(len(z),3,z.shape[-1]) and z.shape[1]==11, "Wrong retrieval inputs")
    distance = np.square(predictions[:,:,None]-z[:,None,CANDIDATES]).mean(-1)
    cols = np.arange(3)
    best = distance[:,cols,cols+1].copy()
    distance[:,cols,cols+1] = np.inf
    return (best < distance.min(-1)).astype(float)


def probe(train: dict, held: dict) -> tuple:
    """Fit only for post-hoc measurement, with no path back to visual forecasts."""
    def deltas(a):
        x = a["z"].astype(float)
        s = a["score_state"]
        u = a["raw"][:,25:].cumsum(1)[:,[4,14,24]]
        return x[:,TARGET]-x[:,5:6], s[:,TARGET]-s[:,5:6], u
    x, y, u = deltas(train)
    _, true, commands = deltas(held)
    # For a predicted zero displacement, both scoring probes report zero.
    def fit(f):
        a = f.transpose(1,0,2)
        b = y.transpose(1,0,2)
        return solve_ridge(a.transpose(0,2,1)@a, a.transpose(0,2,1)@b)
    w = fit(x)
    s = np.einsum("bhd,hdk->bhk", commands, fit(u))
    return w, true, np.square(s-true).mean(-1)


def centered_spectrum(x: np.ndarray) -> dict:
    """Subtract a representative row first so a constant maps to exact zero."""
    return spectrum(x-x[:1])


def history_gate(views: dict) -> bool:
    for view in VIEWS:
        base, added = [views[view]["motion_wide_past_"+k] for k in ("recent","ring")]
        if not ((np.array(added["mse"]) <= .99*np.array(base["mse"])).all()
                and added["retrieval"][-1] >= base["retrieval"][-1]):
            return False
    return True


def score(train: dict, held: dict, predictions: dict) -> dict:
    ids = held["starts"][:,0]
    target = held["z"][:,TARGET].astype(float)
    origin = held["z"][:,5:6].astype(float)
    energy = np.square(target-origin).mean(-1)
    ref = train["z"].astype(float)
    cutoff = np.median(np.square(ref[:, TARGET]-ref[:,5:6]).mean(-1),0)
    probe_matrix, state, command_error = probe(train,held)
    report = dict(episode=ids.tolist(), starts=held["starts"][:,1].tolist(), methods={},
                  support_threshold=cutoff.tolist(), actual_energy=by_episode(energy,ids).tolist(),
                  command_probe_mse=by_episode(command_error,ids).tolist(),
                  large_motion_windows=(energy>cutoff).sum(0).tolist())
    for name, pred in {**predictions, "actual":target}.items():
        delta = pred-origin
        state_delta = np.einsum("bhd,hdk->bhk",delta,probe_matrix)
        errors = dict(mse=np.square(pred-target).mean(-1), retrieval=retrieve(pred,held["z"]),
                      predicted_energy=np.square(delta).mean(-1),
                      state_mse=np.square(state_delta-state).mean(-1))
        rows = {k:by_episode(v, ids) for k,v in errors.items()}
        strata = {}
        for size,mask in (("low",energy<=cutoff),("high",energy>cutoff)):
            item = {}
            for k in ("mse","retrieval"):
                m = errors[k]
                item[k] = [float(by_episode(m[ok,h],ids[ok]).mean()) if ok.any() else None
                           for h,ok in enumerate(mask.T)]
            strata[size]=item
        method = {k:row.mean(0).tolist() for k,row in rows.items()}
        method.update(per_episode={k:v.tolist() for k,v in rows.items()}, motion=strata,
                      forecast_sha256=digest(pred), spectrum=[centered_spectrum(x) for x in pred.transpose(1,0,2)])
        report["methods"][name]=method
    return report


def contrasts(table: dict, spec: dict) -> dict:
    """Episode-paired intervals and Monte Carlo sign flips, conditioned on these checkpoints."""
    main = np.asarray(table[spec["primary"]]["per_episode"]["mse"])[:, -1]
    names = spec["comparisons"]
    diff = np.stack([np.asarray(table[k]["per_episode"]["mse"])[:, -1]-main for k in names], 1)
    check(diff.shape==(32,len(names)), "Wrong independent unit count")
    rng = np.random.default_rng(spec["seed"])
    avg = diff.mean(0)
    trials = rng.integers(0,len(diff), size=(spec["bootstrap"], len(diff)))
    lo, hi = np.quantile(diff[trials].mean(1), [.025,.975], axis=0)
    ndraw = spec["permutation"]
    count = np.zeros(len(avg))
    for i in range(0,ndraw,2000):
        sign = 2*rng.integers(0,2,(min(2000,ndraw-i),len(diff)))-1
        count += (np.abs(sign@diff/len(diff)) >= np.abs(avg)-1e-13).sum(0)
    p = (1+count)/(ndraw+1)
    order = p.argsort()
    holm = np.empty_like(p)
    holm[order] = np.minimum(1., np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return {k:dict(mse_reduction=float(avg[j]), ci95=[float(lo[j]),float(hi[j])],
                   lower_error_episodes=int((diff[:,j]>0).sum()), p_two_mc=float(p[j]), holm=float(holm[j]))
            for j,k in enumerate(names)}


def average(cells: list[dict]) -> dict:
    check(all(set(c)==set(cells[0]) for c in cells), "Missing comparator")
    out = {}
    for name in cells[0]:
        all_rows = {k:np.mean([r[name]["per_episode"][k] for r in cells],axis=0) for k in METRICS}
        out[name] = {k:x.mean(0).tolist() for k,x in all_rows.items()}
        out[name]["per_episode"] = {k:x.tolist() for k,x in all_rows.items()}
        out[name]["effective_rank"] = np.mean(
            [[v["rank"] for v in r[name]["spectrum"]] for r in cells], axis=0).tolist()
        out[name]["relative_to_hold"] = np.mean(
            [np.asarray(r[name]["mse"])/r["hold"]["mse"] for r in cells], axis=0).tolist()
    return out


def evaluate(home: Path, directory: Path, results: Path, split: str, expected: str | None) -> dict:
    lock = require_selection(results,directory,expected) if split=="test" else None
    gpu = e1.bind_gpu()
    for name in assets.FILES:
        assets.verify(home/"real-pusht"/name, name)
    original = {s:data.inputs(home/"real-pusht",s) for s in ("support", split)}
    a,b = original.values()
    check(not np.intersect1d(a["frames"],b["frames"]).size and
          np.array_equal(a["statistics"],b["statistics"]), "Contamination between partitions")
    records, views, fits = {}, {}, {}
    for view in VIEWS:
        for s in ("support",split):
            rgb = [read(directory/f"{s}-{view}-s{seed}.json")["rgb"] for seed in TRAIN]
            check(all(h==rgb[0] for h in rgb), "Inconsistent frames for different weights")
        for seed in TRAIN:
            train, held = [load_checked(home,directory,s,view,seed,gpu,original[s],expected)
                           for s in ("support",split)]
            pred, fit = adapters.proposals(train,held,"cuda:0")
            key = f"{view}-s{seed}"
            fits[key] = fit
            record = score(train,held,pred)
            records[key] = record
            print(key, len(pred), "methods", {k:round(record["methods"][k]["mse"][-1],6)
                  for k in ("context","hold","image_jepa_command","motion_wide_ring")}, flush=True)
        views[view] = average([records[f"{view}-s{seed}"]["methods"] for seed in TRAIN])
    macro = average([r["methods"] for r in records.values()])
    out = dict(split=split, revision=assets.REVISION, episodes=list(range(*data.SPLITS[split])),
               windows=len(b["starts"]), selection=expected, sources=sources(), prior=prior_digests(directory),
               device=gpu, records=records, views=views, macro=macro, fits=fits)
    if lock:
        out["past_gate_on_validation"] = lock["past_gate"]
        out["contrasts"] = contrasts(macro, lock)
        val = read(results/"validation.json")
        check(json.loads(json.dumps(fits))==val["fits"], "Learning changed after validation")
    else:
        out["past_gate_on_validation"] = history_gate(views)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("validation","freeze","test"))
    p.add_argument("--home",type=Path,default=e1.DEFAULT_HOME)
    p.add_argument("--directory",type=Path,default=data.DEFAULT_DIR)
    p.add_argument("--results",type=Path,default=data.DEFAULT_RESULTS)
    p.add_argument("--selection")
    p.add_argument("--candidate",default="motion_wide_ring")
    p.add_argument("--reason",default="")
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    d,folder = args.directory,args.results
    if args.command=="freeze":
        check(not any(d.glob("test-*")) and not (folder/"test.json").exists(),
              "Test already collected")
        lock = selection(folder,d,args.candidate,args.reason)
        path = folder/"selection.json"
        with path.open("x", encoding="utf8") as f:
            json.dump(lock, f, allow_nan=False, indent=2, sort_keys=True)
            f.write("\n")
        print(e1.sha256_file(path))
        return
    check(bool(args.selection)==(args.command=="test"), "Require selection for test only")
    doc = evaluate(args.home,d,folder,args.command,args.selection)
    path = folder/(args.command+".json")
    if args.verify or path.exists():
        check(read(path)==json.loads(json.dumps(doc,allow_nan=False)), "Changed result")
        print("Verified",path)
    else:
        e1.write_json(path,doc)
        print("Saved",path)


if __name__ == "__main__":
    main()
