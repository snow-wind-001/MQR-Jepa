"""Replay and learn from the additional clean PushT support, with no validation access."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from multiprocessing import get_context
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_actor_metric as metric
from experiments import mqr_jepa_clean_pusht as clean
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc
from mqr.jepa import actor_metric, arrival_memory

CACHE = clean.HOME/"cache/clean-pusht"
IMAGES = CACHE/"images"
LATENTS = CACHE/"latents"
SCORES = CACHE/"prequential"
RENDERED = clean.OUT/"images.json"
FITTED = clean.OUT/"readouts.json"
SUPPORT = {"support": (clean.OUT.name, "verified.json", "arrival-clean")}


def versions() -> dict:
    files = [Path(__file__), clean.PROTOCOL, metric.PROTOCOL, Path(clean.__file__), Path(metric.__file__),
             Path(metric.prior.__file__), Path(actor_metric.__file__), Path(arrival_memory.__file__)]
    return dict(**enc.code(), **{f.name: e1.sha256_file(f) for f in files})


def verified(lock: str) -> tuple[dict, str]:
    paths, facts, lengths = clean.prepare()
    cfg = clean.panel.selection(clean.OUT, lock)["design"]
    check(cfg == clean.design(facts), "Changed support assignment")
    records = read(clean.OUT/"verified.json")
    check(records["selection"] == lock and len(records["inputs"]) == 36, "Missing source records")
    sources = {}
    for w in TRAIN:
        for draw in clean.GROUPS["support"]:
            key = clean.key(w, draw)
            meta = dict(weight=w, draw=draw, panel="support")
            for m in ("direct", "identity"):
                filename = f"{key}-{m}.json"
                clean.verify(clean.OUT, filename, lock, paths[draw], lengths, w, draw, m)
                meta[m] = e1.sha256_file(clean.OUT/filename)
                check(meta[m] == records["inputs"][filename], "Changed input trace")
            sources[key] = meta
    return sources, facts["action_statistics"]


def recover(payload: tuple) -> dict:
    with patch.object(frames, "CACHE", IMAGES), patch.object(frames, "PANELS", SUPPORT):
        return frames.render_cell(payload)


def images(lock: str, workers: int, verify: bool) -> None:
    records, action_stats = verified(lock)
    IMAGES.mkdir(parents=True, exist_ok=True)
    code = versions()
    panels = {}
    items = [(key, v, verify) for key, v in records.items()]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for key, meta in zip(records, pool.map(recover, items), strict=True):
            panels[key] = meta
            print("Support RGB", key, meta["images"], flush=True)
    count = sum(r["images"] for r in panels.values())
    check(len(panels) == 18 and code == versions(), "Incomplete frames")
    frames.save(RENDERED, dict(protocol=code, inputs=records, lock=lock, panels=panels,
                               action_statistics=action_stats, count=count), verify)
    print("Checked support frames", count, flush=True)


def cache(path: Path, fields: dict, verify: bool) -> dict:
    hashes = {k: digest(v) for k, v in fields.items()}
    if path.exists() or verify:
        with np.load(path, allow_pickle=False) as f:
            check(hashes == {k: digest(f[k]) for k in f.files}, "Changed stream measurements")
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **fields)
    return hashes


def learn(lock: str, verify: bool) -> None:
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    gpu = e1.bind_gpu()
    source, action_stats = verified(lock)
    raw = read(RENDERED)
    code = versions()
    check(raw["inputs"] == source and raw["protocol"] == code and raw["lock"] == lock and
          raw["action_statistics"] == action_stats, "Unverified source")
    check(set(raw["panels"]) == set(source) and all(
        all(raw["panels"][key][k] == v for k, v in r.items()) for key, r in source.items()),
        "Image origin or input digest does not match the paired support")
    LATENTS.mkdir(parents=True, exist_ok=True)
    SCORES.mkdir(parents=True, exist_ok=True)
    transform = evaluator.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))
    processor = evaluator.swm.policy.BasePolicy(transform={"pixels": transform})
    result, weights = {}, {}
    with h5py.File(clean.HOME/"datasets/pusht_expert_train.h5", "r") as archive, \
            patch.object(frames, "PANELS", SUPPORT), patch.object(frames, "CACHE", IMAGES), \
            sdpa_kernel_context("math"):
        scaler = enc.scaling(archive, source)["support"]
        check(digest(np.stack([scaler.mean_, scaler.scale_])) == action_stats, "Different action scale")
        for w in TRAIN:
            weights_path = e1.checkpoint(clean.HOME, "pusht", w)
            expected = e1.sha256_file(clean.HOME/"checkpoints"/weights_path)
            model = evaluator.swm.wm.utils.load_pretrained(weights_path).eval().requires_grad_(False).to("cuda:0")
            fit, history = metric.Fits(), {}
            for d in clean.GROUPS["support"]:
                key = clean.key(w, d)
                meta = raw["panels"][key]
                data, parent = enc.collect(key, meta, archive, scaler, model, processor)
                check(parent["checkpoint"] == expected and parent["observation_count"] == meta["images"],
                      "Wrong support checkpoint or image count")
                check(cache(LATENTS/(key+".npz"), data, verify) == parent["sha256"], "Changed latent rows")
                trace = read(clean.OUT/f"{key}-identity.json")["trace"]
                # cell() commits all forecasts before measurement and parameter updates.
                scored, item = metric.cell(data, np.array(trace["live_steps"]), model, fit, True)
                hashes = cache(SCORES/(key+".npz"), scored, verify)
                history[key] = fit.state()
                result[key] = dict(parent=parent, metrics=item, scores=hashes)
                print("Learned", key, item["count"], flush=True)
            weights[str(w)] = dict(frozen=fit.state(), history=history, checkpoint=expected)
            del model, fit
            gc.collect()
            torch.cuda.empty_cache()
    check(len(result) == 18 and sum(v["metrics"]["count"] for v in result.values()) == raw["count"]
          and code == versions(), "Incomplete observations")
    content = dict(weights=weights, panels=result, gpu=gpu, action_statistics=action_stats, code=code,
                   scope="extra_source_support_only", lock=lock, images=e1.sha256_file(RENDERED))
    frames.save(FITTED, content, verify)
    print("Verified readouts", len(result), raw["count"], e1.sha256_file(FITTED), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("images", "learn"))
    parser.add_argument("--selection", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    check(1 <= args.workers <= 12, "Unexpected number of replay workers")
    if args.stage == "images":
        images(args.selection, args.workers, args.verify)
    else:
        learn(args.selection, args.verify)
