"""Frozen actor evaluation of start-anchored, orthogonal trajectory readouts on old PushT batches."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_features import spectrum
from experiments import mqr_jepa_actor_metric as metric
from experiments import mqr_jepa_arrival_memory as prior
from experiments import mqr_jepa_arrival_translation as translation
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_motion_joint as motion
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc
from mqr.jepa import motion_rotation as rotation

NAMES = rotation.NAMES
PROTOCOL = ROOT/"analysis/mqr_jepa_motion_rotation_protocol.md"
OUTPUT = frames.OUT/"rotation.json"
CACHE = enc.HOME/"cache/pusht-motion-rotation"


def versions() -> dict:
    files = [PROTOCOL, Path(__file__), Path(rotation.__file__), Path(translation.__file__),
             Path(motion.__file__), motion.OUTPUT, metric.OUTPUT, prior.OUTPUT,
             ROOT/"test_mqr_jepa_motion_rotation.py", ROOT/"analysis/mqr_jepa_motion_rotation.py"]
    return {str(p.resolve().relative_to(ROOT)): e1.sha256_file(p) for p in files}


@torch.inference_mode()
def forecast(model, start: torch.Tensor, path: torch.Tensor, goal: torch.Tensor,
             commands: torch.Tensor, maps: dict) -> tuple[np.ndarray, np.ndarray]:
    """Only the nominal forecast, goal, actions and past-only readout are visible."""
    check(tuple(maps) == NAMES, "Unexpected readout order")
    z = torch.stack([path if key == "frozen" else rotation.transform(start, path, maps[key])
                     for key in NAMES])
    a = [prior.actor(model, z[:, :, k], goal, commands[:, k], k+1) for k in range(4)]
    actions = torch.stack(a, dim=2)
    check(float((actions[0]-commands[:, 1:]).abs().max()) < 1.e-4, "Incorrect original actor")
    return z.permute(1, 2, 0, 3).cpu().numpy(), actions.permute(1, 2, 0, 3).cpu().numpy()


def geometry(start: np.ndarray, pred: np.ndarray, full: np.ndarray, maps: dict) -> dict:
    """Include the true start in the pairwise distances of each imagined path."""
    d = pred.astype(np.float64)-start[:, None, None]
    x = np.pad(d, ((0, 0), (1, 0), (0, 0), (0, 0)))
    i, j = np.triu_indices(6, k=1)
    distance = np.linalg.norm(x[:, i]-x[:, j], axis=-1)
    deviations = np.abs(distance-distance[:, :, :1]).max(axis=(0, 1))
    ranks = [spectrum(a)["rank"] for a in d[full, -1].transpose(1, 0, 2)]
    info = {}
    for k, name in enumerate(NAMES):
        r = maps[name]
        error = float(np.abs(r.T@r-np.eye(len(r))).max())
        det = float(np.linalg.det(r))
        if name in rotation.ROTATIONS:
            check(error < 1.e-10 and abs(det-1.) < 1.e-9 and deviations[k] < 2.e-5
                  and abs(ranks[k]-ranks[0]) < 1.e-4, "Invalid isometry")
        info[name] = dict(orthogonality=error, determinant=det, rank=ranks[k], distance=deviations[k].item())
    return info


def archive(key: str, arrays: dict, verify: bool) -> dict:
    hashes = {k: digest(v) for k, v in arrays.items()}
    path = CACHE/(key+".npz")
    if verify or path.exists():
        with np.load(path, allow_pickle=False) as f:
            check({k: digest(f[k]) for k in f.files} == hashes, "Changed rotation cache")
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **arrays)
    return hashes


def cell(key: str, meta: dict, reference: dict, model, fit: rotation.MotionReadout,
         verify: bool) -> tuple[dict, dict]:
    data = enc.load(key, meta)
    inputs = [torch.as_tensor(data[k][100:], device=metric.DEVICE) for k in ("start", "path", "goal", "commands")]
    maps, counts = fit.matrices()
    pred, act = forecast(model, *inputs, maps)
    before = digest(fit.stats.cpu().numpy())
    row = read(frames.DEV/frames.PANELS[meta["panel"]][0]/f"{key}-identity.json")
    steps = np.asarray(row["trace"]["live_steps"])
    reached, live = (m[100:] for m in prior.masks(steps, data["plan"], data["slots"]))
    target, err = translation.verify_reference(key, reference, 100, pred, act, reached, live)
    with patch.object(motion, "NAMES", NAMES):
        values = motion.metrics(data, steps, pred, act, target)
    matrices = {m: x.cpu().numpy() for m, x in maps.items()}
    geom = geometry(data["start"][100:], pred, reached[:, -1], matrices)
    hashes = archive(key, dict(forecast=pred, action=act, matrices=np.stack(list(matrices.values())),
                               target=target, **{f"metric_{k}": v for k, v in values.items()}), verify)
    report = dict(panel=meta["panel"], draw=meta["draw"], weight=meta["weight"], hashes=hashes,
                  geometry=geom, actor_error=err, rows=fit.count, planes=counts, before=before,
                  full=int(reached[:, -1].sum()), eligible=int(live[:, :4].sum()))
    if meta["panel"] == "source":
        fit.observe(*inputs[:2], torch.as_tensor(data["observed"][100:], device=metric.DEVICE),
                    torch.as_tensor(reached, device=metric.DEVICE))
    report.update(after=digest(fit.stats.cpu().numpy()), after_count=fit.count)
    return report, values


def summarize(records: dict, scores: dict, earlier: dict) -> dict:
    panels = {}
    for label, results in scores.items():
        macro = {k: {m: float(np.mean([w["scores"][k][m] for w in results.values()])) for m in NAMES}
                 for k in results["0"]["scores"]}
        if label != "source":
            expected = earlier["panels"][label]["macro"]
            check(all(abs(expected[k]["frozen"]-values["frozen"]) < 1.e-7 for k, values in macro.items()),
                  "Different original scores")
        rank = {}
        for w in TRAIN:
            rows = [r for r in records.values() if r["panel"] == label and r["weight"] == w]
            rank[str(w)] = {m: float(np.average([r["geometry"][m]["rank"] for r in rows],
                                                weights=[r["full"] for r in rows])) for m in NAMES}
        macro["rank"] = {m: float(np.mean([r[m] for r in rank.values()])) for m in NAMES}
        passed = {k: v["adaptive"] < v["frozen"] if k in ("action", "endpoint")
                  else v["adaptive"] >= v["frozen"]
                  for k, v in macro.items() if k in ("action", "endpoint", "temporal", "action_cosine")}
        panels[label] = dict(weights=results, rank=rank, macro=macro, passed=passed)
    return dict(panels=panels, fork=all(all(panels[p]["passed"].values()) for p in motion.PANELS))


def run(verify: bool) -> None:
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    gpu, sources = e1.bind_gpu(), versions()
    original, earlier = read(metric.OUTPUT), read(motion.OUTPUT)
    inputs, hashes = prior.inputs()
    check(hashes == read(prior.OUTPUT)["inputs"] and earlier["code"] == motion.versions()
          and original["setup"] == metric.version() and original["gpu"] == gpu, "Different support")
    CACHE.mkdir(parents=True, exist_ok=True)
    records, results = {}, {s: {} for s in frames.PANELS}
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            checkpoint = e1.checkpoint(enc.HOME, "pusht", w)
            sha = e1.sha256_file(enc.HOME/"checkpoints"/checkpoint)
            model = swm.wm.utils.load_pretrained(checkpoint).requires_grad_(False).eval().to(metric.DEVICE)
            fit = rotation.MotionReadout(192, metric.DEVICE)
            frozen = None
            for label in frames.PANELS:
                entries = []
                for key, meta in sorted(inputs.items(), key=lambda r: r[1]["draw"]):
                    if meta["weight"] != w or meta["panel"] != label:
                        continue
                    check(meta["checkpoint"] == sha, "Incorrect checkpoint")
                    records[key], values = cell(key, meta, original["panels"][key], model, fit, verify)
                    if label == "source":
                        frozen = records[key]["after"]
                    else:
                        check(frozen == records[key]["before"] == records[key]["after"], "Evaluation update")
                    entries.append(values)
                    print("Motion rotation", key, flush=True)
                check(len(entries) == 6, "Missing batch")
                with patch.object(motion, "NAMES", NAMES):
                    results[label][str(w)] = motion.aggregate(entries, earlier["thresholds"][str(w)])
            del model, fit
            gc.collect()
            torch.cuda.empty_cache()
    check(len(records) == 54 and sources == versions(), "Incomplete or modified inputs")
    result = dict(scope="old_panels_motion_rotation", code=sources, gpu=gpu, records=records,
                  methods=list(NAMES), **summarize(records, results, earlier))
    frames.save(OUTPUT, result, verify)
    print("Checked rotations", len(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
