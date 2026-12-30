"""Replay real-history error memory and compare controllers' frozen visual backbones.

The original data are RGB trajectories and recorded commands, not closed-loop
rollouts under the new predictions. Recompute the geometry by normalized sums
and fit all prefix coefficients independently of the online implementation.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, TRAIN, check, digest, read
from analysis.mqr_jepa_intact_features import spectrum
from analysis.mqr_jepa_intact_response import retrieval
from experiments import mqr_jepa_intact_eval as e1
from experiments.mqr_jepa_intact_history import BATCH, N, PROTOCOL, inputs
from mqr.jepa.intact_history import FRAME_WRITERS, FITS, HORIZONS, OnlineVisualHistory, choose_growth

IDX = [h-1 for h in HORIZONS]
TARGETS = [5+h for h in HORIZONS]
CUT = 512


def reference_features(z: np.ndarray, previous: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Reconstruct the half-angle update with ordinary normalized addition."""
    def norm(x):
        return np.sqrt(np.sum(x*x, axis=-1, keepdims=True))
    def unit(x):
        return x/np.maximum(norm(x), 1e-12)
    err = z[:, 1:]-previous
    early = err[:, :4]
    scale = np.sqrt(np.mean(np.square(early).sum(2), axis=1))[:, None]
    valid = norm(early) > 1e-10
    keys = np.where(valid, unit(early), 0.)
    out = {"recent":np.zeros_like(early[:, 0])}
    for name, order in (("ring", (0,1,2,3)), ("swap", (0,2,1,3))):
        pole = np.zeros((len(z), z.shape[-1]+1))
        pole[:, -1] = 1.
        for i in order:
            key = np.column_stack((keys[:, i], np.zeros(len(z))))
            new = pole+key
            pole = np.where((norm(new)>1e-10) & valid[:, i], unit(new), pole)
        out[name] = unit(pole[:, :-1])*scale
    ema = np.zeros_like(early[:, 0])
    for i in range(4):
        ema = np.where(valid[:, i], (ema+keys[:, i])/2, ema)
    out.update(sum=unit(keys.sum(1))*scale, ema=unit(ema)*scale, last=keys[:, -1]*scale)
    q = np.broadcast_to(z[:, -1:], p.shape)
    v = np.broadcast_to(err[:, -1:], p.shape)
    return np.stack([np.stack((p-q, q, v, np.broadcast_to(out[name][:,None],p.shape)), -1)
                     for name in FITS])


def reference_multi(z: np.ndarray, previous: np.ndarray, p: np.ndarray, commands: np.ndarray) -> np.ndarray:
    """Independent frame rotations using matrix products on the two-dimensional span."""
    def length(x):
        return np.linalg.norm(x, axis=-1, keepdims=True)
    def unit(x):
        return x/np.maximum(length(x), 1e-12)
    batch, _, width = z.shape
    errors = z[:, 1:]-previous
    early = errors[:, :4]
    scale = np.sqrt(np.mean(np.square(early).sum(2), axis=1))[:, None, None]
    q = np.stack([commands[:, 5:5+h].mean(1) for h in HORIZONS], 1)
    axes = [np.zeros_like(p)]
    for name in FRAME_WRITERS:
        basis = np.broadcast_to(np.eye(width+2, 2, k=-width), (batch, width+2, 2)).copy()
        sequence = [0,2,1,3] if name == "swap" else range(4)
        for i in sequence:
            a = commands[:, [0,2,1,3][i] if name == "misaligned" else i]
            e = early[:, i]
            valid = (length(a) > 1e-6) & (length(e) > 1e-6)
            c = unit(a)
            y = np.column_stack((unit(e), np.zeros((batch,2))))
            if name in ("sum","ema","last"):
                new = {"sum":1., "ema":.5, "last":0.}[name]*basis + y[:, :, None]*c[:, None]
            else:
                u = (basis @ c[:, :, None])[:, :, 0]
                if name == "free":
                    half = unit(u)+y
                    valid &= (length(u)>1e-6) & (length(half)>1e-6)
                    new = basis + (unit(half)-u)[:, :, None]*c[:, None]
                else:
                    projection = np.sum(u*y, 1, keepdims=True)
                    normal = y-projection*u
                    valid &= length(normal)>1e-6
                    plane = np.stack((u, unit(normal)), -1)
                    angle = .5*np.arctan2(length(normal),projection)
                    s,t = np.sin(angle), np.cos(angle)
                    rot = np.column_stack((t,-s,s,t)).reshape(-1, 2, 2)
                    new = basis + plane @ ((rot-np.eye(2)) @ (plane.transpose(0,2,1) @ basis))
            basis = np.where(valid[...,None], new, basis)
        if name in ("ring","swap","misaligned"):
            check(np.max(np.abs(basis.transpose(0,2,1) @ basis-np.eye(2))) < 1e-9, "Basis not orthonormal")
        direction = q @ basis[:, :-2].transpose(0,2,1)
        axes.append(np.where(length(direction)>1e-10, scale*unit(direction), 0.))
    current = np.broadcast_to(z[:, -1:],p.shape)
    recent = np.broadcast_to(errors[:, -1:],p.shape)
    return np.stack([np.stack((p-current, current, recent, axis), -1) for axis in axes])


def refit(prefix: list[tuple[np.ndarray,np.ndarray]], count: int) -> np.ndarray:
    """Fit from scratch on the completed prefix; no recursive Gram updates."""
    result = np.zeros((count, len(HORIZONS), 4))
    if not prefix:
        return result
    for h in range(len(HORIZONS)):
        y = np.concatenate([v[:, h].reshape(-1) for _,v in prefix])
        for i in range(count):
            x = np.concatenate([f[i, :, h].reshape(-1, 4) for f,_ in prefix])
            penalty = np.sqrt(.05*np.maximum(np.square(x).sum(0), 1e-24))
            result[i,h] = np.linalg.lstsq(np.vstack((x, np.diag(penalty))), np.r_[y,np.zeros(4)], rcond=None)[0]
    return result


def analyze(values: dict, device: str, multi_axis: bool = False) -> dict:
    """Compare every issued row against a pre-update independent solution."""
    learner = OnlineVisualHistory(device=device, multi_axis=multi_axis)
    prefix, log, tail = [], [], {}
    y_eval = []
    accepted, final = None, None
    for start in range(0, N, BATCH):
        check(learner.count == min(start, CUT) and len(log) == start//BATCH,
              "Incomplete learning or validation batch")
        ids = slice(start, start+BATCH)
        # Read the actual future image features only after learner.predict().
        z = values["z"][ids, :6].astype(np.float64)
        history = values["one_step"][ids].astype(np.float64)
        future = values["context"][ids].astype(np.float64)
        p = future[:, IDX]
        if start == CUT:
            check(len(log) == 16 and [r["learning_count_before"] for r in log[8:]]
                  == list(range(256, CUT, 32)), "Wrong candidate interval")
            recent, ring = [torch.tensor([b["mse"][key] for b in log[-8:]], dtype=torch.float64,
                                         device=device) for key in ("recent","ring")]
            accepted = choose_growth(recent,ring)
            expected = all(sum(b["mse"]["ring"][i] < b["mse"]["recent"][i] for b in log[8:]) >= 6 and
                           sum(b["mse"]["ring"][i] for b in log[8:]) <=
                           .99*sum(b["mse"]["recent"][i] for b in log[8:]) for i in range(3))
            check(accepted == expected, "Different admission decision")
            learner.freeze()
            final = refit(prefix, len(learner.fits))
            prefix.clear()
        ref = refit(prefix, len(learner.fits)) if start < CUT else final
        beta = learner.coefficients().cpu().numpy()
        check(np.allclose(beta, ref, atol=1e-8, rtol=1e-8), "Batch coefficients differ from full-prefix fit")
        data = [z,history,future]
        if multi_axis:
            stats = values["statistics"]
            physical = values["actions"][ids].reshape(BATCH,10,5,2)*stats[1]+stats[0]
            data.append(physical.mean(2))
        predict = learner.predict(*(torch.as_tensor(x, device=device) for x in data))
        predicted = {k:v.cpu().numpy() for k,v in predict.items()}
        features = reference_multi(z, history, p, data[-1]) if multi_axis else reference_features(z, history, p)
        parts = features*ref[:,None,:,None,:]
        expected = p + parts.sum(-1)
        for i, name in enumerate(learner.fits):
            check(np.allclose(predicted[name], expected[i], atol=1e-8, rtol=1e-8),
                  "Independent rotation or readout mismatch")
        masked = p + parts[learner.fits.index("ring"), ..., :3].sum(-1)
        check(np.allclose(predicted["masked"], masked, atol=1e-8, rtol=1e-8), "Masked readout mismatch")
        predicted.update(frozen=p, cold=values["cold"][ids][:, IDX].astype(np.float64),
                         persistence=np.broadcast_to(z[:, -1:], p.shape))
        actual = values["z"][ids][:, TARGETS].astype(np.float64)
        if start < CUT:
            prefix.append((features, actual-p))
            learner.observe(torch.as_tensor(actual, device=device))
        else:
            predicted["admitted"] = predicted["ring" if accepted else "recent"]
            check(learner.count == CUT, "Test-time learning")
            for k,item in predicted.items():
                tail.setdefault(k, []).append(item)
            y_eval.append(actual)
        log.append({"batch":start//BATCH, "learning_count_before":min(start, CUT),
                    "coefficients_before":beta.tolist(),
                    "mse":{k:np.square(a-actual).mean((0,2)).tolist() for k,a in predicted.items()}})
    targets = np.concatenate(y_eval)
    results = {}
    for j,h in enumerate(HORIZONS):
        y = targets[:, j]
        report = {"actual":spectrum(y), "methods":{}}
        for name, rows in tail.items():
            yhat = np.concatenate(rows)[:, j]
            err = np.square(yhat-y).mean(1)
            report["methods"][name] = {"mse":float(err.mean()), "per_window":err.tolist(),
                                       **retrieval(yhat, y)}
        results[str(h)] = report
    return {"batches":log, "admitted":accepted, "heldout":results, "fit_order":list(learner.fits),
            "calibration_data":learner.count, "stored_fit_bytes":sum(
                x.numel()*x.element_size() for x in (learner.gram, learner.rhs))}


def load_checked(home: Path, directory: Path, task: str, seed: int, originals: tuple, uuid: str) -> dict:
    base = directory/f"{task}-s{seed}"
    meta = read(base.with_suffix(".json"))
    check(meta["scope"] == "conditional_history_only" and meta["task"] == task
          and meta["train_seed"] == seed and not meta["smoke"] and uuid == meta["physical_gpu"],
          "Wrong sample or model")
    receipt = read(home/"meta"/f"verified-{task}.json")
    check(receipt["output"]["datasets/"+TASKS[task]+".h5"] == meta["input_sha256"], "Dataset changed")
    manifest = read(home/"meta/e1_MANIFEST.json")
    group = next(g for g in manifest["training_seeds"] if g["seed"] == seed)
    model = next(v for v in group["shards"] if v["task"] == task)
    check(meta["weight_sha256"] == model["sha256"] == e1.sha256_file(home/model["path"]), "Wrong weight")
    for k,src in meta["source_sha256"].items():
        path = {PROTOCOL.name:PROTOCOL, Path(__file__).name:ROOT/"experiments"/Path(__file__).name}.get(
            k, e1.REFERENCE/k)
        check(e1.sha256_file(path) == src, "Collector or source changed")
    with np.load(base.with_suffix(".npz"), allow_pickle=False) as data:
        arrays = {key:data[key] for key in data.files}
    check({k:digest(v) for k,v in arrays.items()} == meta["arrays"], "Incorrect data digest")
    split, _, actions, stats = originals
    check(np.array_equal(np.array(split.starts), arrays["starts"]) and np.array_equal(actions, arrays["actions"])
          and np.array_equal(stats, arrays["statistics"])
          and meta["split"] == {k:digest(np.array(v)) for k,v in vars(split).items()},
          "Changed sampling or command blocks")
    check(arrays["z"].shape == (N,11,192) and all(arrays[m].shape == (N,5,192)
          for m in ("one_step","cold","context")), "Embedding shapes")
    return arrays


def collect(home: Path, directory: Path, task: str, multi_axis: bool = False) -> dict:
    import h5py
    import hdf5plugin  # noqa: F401

    gpu = e1.bind_gpu()
    with h5py.File(home/"datasets"/(TASKS[task]+".h5"), "r") as f:
        originals = inputs(f)
    by_weight, manifests = {}, {}
    first = None
    for seed in TRAIN:
        arrays = load_checked(home, directory, task, seed, originals, gpu)
        manifest = read(directory/f"{task}-s{seed}.json")
        check(first is None or first == manifest["images"], "The RGB inputs differed")
        first = manifest["images"]
        by_weight[str(seed)] = analyze(arrays, "cuda:0", multi_axis)
        manifests[str(seed)] = manifest
    aggregate = {}
    for h in map(str, HORIZONS):
        block = [g["heldout"][h]["methods"] for g in by_weight.values()]
        aggregate[h] = {k:{"mse":float(np.mean([b[k]["mse"] for b in block])),
                             "top1":sum(b[k]["top1"] for b in block), "n":sum(b[k]["n"] for b in block),
                             "rank":float(np.mean([b[k]["spectrum"]["rank"] for b in block]))}
                        for k in block[0]}
    paths = [Path(__file__).resolve(), ROOT/"mqr/jepa/intact_history.py", PROTOCOL]
    if multi_axis:
        paths.extend((ROOT/"analysis/mqr_jepa_visual_frame_protocol.md", ROOT/"mqr/jepa/intact_frame.py"))
    return {"task":task, "multi_axis":multi_axis, "scope":"offline_conditional_forecast", "weights":by_weight,
            "heldout":aggregate, "starts":list(map(list,originals[0].starts)), "records":manifests,
            "source_sha256":{str(p.relative_to(ROOT)):e1.sha256_file(p) for p in paths}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path, default=e1.DEFAULT_HOME)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--multi-axis", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    check(not args.multi_axis or args.task != "cube", "Two-axis study only")
    result = collect(args.home, args.cache, args.task, args.multi_axis)
    if args.out.exists() or args.verify:
        check(read(args.out) == result, "Visual history results changed")
    else:
        e1.write_json(args.out, result)
    print("Admission", {k:v["admitted"] for k,v in result["weights"].items()})
    for h,rows in result["heldout"].items():
        for k,r in rows.items():
            print(h,k,round(r["mse"],6),r["top1"],round(r["rank"],3))


if __name__ == "__main__":
    main()
