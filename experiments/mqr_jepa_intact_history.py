"""Collect matched, real-history forecasts on ordinary released LeWM trajectories.

Separate from E1 control. Uses more real observations and the future recorded
actions. Stores the exact latent arrays for repeatable offline calibration.
No privileged environment state, success flags or goal images are inputs.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, TRAIN, check, digest, read, starts_from_rows
from experiments import mqr_jepa_intact_eval as e1

SAMPLE_SEED = 74231
BATCH = 32
N = 1024
BLOCKS = 10
PROTOCOL = ROOT/"analysis/mqr_jepa_visual_memory_protocol.md"


@dataclass(frozen=True)
class HistorySplit:
    starts: list[tuple[int, int]]
    statistics: list[int]
    formal: list[int]
    development: list[int]
    mixed: list[int]


def history_split(lengths: np.ndarray, formal: set[int]) -> HistorySplit:
    """Draw complete episodes without looking at contents, outcomes or actions."""
    check(lengths.ndim == 1 and min(lengths) > 0 and set(range(len(lengths))) >= formal,
          "Invalid trajectory metadata")
    remaining = sorted(set(np.flatnonzero(lengths > 25).tolist())-formal)
    count = max(100, min(400, len(remaining)//4))
    check(len(remaining) >= count + 768 + N, "Insufficient independent episodes")
    dev = set(np.random.default_rng(51211).choice(remaining, count, replace=False).tolist())
    candidates = sorted(set(remaining)-dev)
    mixed = set(np.random.default_rng(631183).choice(candidates, 768, replace=False).tolist())
    eligible = sorted(e for e in candidates if lengths[e] >= 51 and e not in mixed)
    check(len(eligible) >= N, "Too few independent 51-frame episodes")
    rng = np.random.default_rng(SAMPLE_SEED)
    selected = rng.choice(eligible, N, replace=False).tolist()
    starts = [(i, int(rng.integers(lengths[i]-50))) for i in selected]
    train = sorted(set(range(len(lengths))) - formal - dev - mixed - set(selected))
    check(bool(train) and len(selected) == len(set(selected)), "No calibration split")
    return HistorySplit(starts, train, sorted(formal), sorted(dev), sorted(mixed))


def inputs(f) -> tuple[HistorySplit, np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.preprocessing import StandardScaler

    ep = f["episode_idx" if "episode_idx" in f else "ep_idx"][:].reshape(-1).astype(np.int64)
    step = f["step_idx"][:].reshape(-1).astype(np.int64)
    length = f["ep_len"][:].reshape(-1).astype(np.int64)
    offset = f["ep_offset"][:].reshape(-1).astype(np.int64)
    formal = {e for s in (0, 1, 42) for e, _ in starts_from_rows(ep, step, s)}
    split = history_split(length, formal)
    roots = np.array([offset[e]+t for e,t in split.starts])
    idx = roots[:, None]+np.arange(51)
    check(np.array_equal(ep[idx], np.broadcast_to(np.array(split.starts)[:, :1], idx.shape))
          and np.all(np.diff(step[idx], axis=1) == 1)
          and np.array_equal(step[roots], np.array(split.starts)[:, 1]),
          "Transition crosses episode or skips steps")
    u = f["action"][:]
    data = u[np.isin(ep, split.statistics)]
    stats = StandardScaler().fit(data[~np.isnan(data).any(1)])
    raw = u[idx[:, :-1]].copy()
    check(np.isfinite(raw).all(), "Missing observed command")
    blocks = stats.transform(raw.reshape(-1, u.shape[-1])).reshape(len(idx), BLOCKS, -1)
    return split, roots, blocks.astype(np.float32), np.stack([stats.mean_, stats.scale_])


@torch.inference_mode()
def forecast(model, past: torch.Tensor, actions: torch.Tensor) -> dict[str, torch.Tensor]:
    """Predict from [B,6,D] real history and [B,10,5A] actions. No targets accepted."""
    check(past.ndim == 3 and past.shape[1] == 6 and actions.shape[:2] == (len(past), BLOCKS)
          and actions.ndim == 3 and torch.isfinite(actions).all() and torch.isfinite(past).all(),
          "Expect exactly six real frames and ten commands")
    width = model.predictor.pos_embedding.size(1)
    check(width == 3, "Unexpected released context")
    predicted = []
    for t in range(5):
        # No real frame after the start of block t is visible to this forecast.
        z = past[:, :t+1]
        h = torch.cat([actions[:, :t], torch.zeros_like(actions[:, :1])], 1)
        z, _ = model.rollout_one_step(z, actions[:, t], h, width)
        predicted.append(z[:, -1])
    result = {"one_step":torch.stack(predicted, 1)}
    for name, n in (("cold",1), ("context",3)):
        z = past[:, -n:]
        h = torch.cat([actions[:, 6-n:5], torch.zeros_like(actions[:, :1])], 1)
        for t in range(5, 10):
            z, h = model.rollout_one_step(z, actions[:, t], h, width)
        result[name] = z[:, n:]
    return result


def read_pixels(f, roots: np.ndarray, first: int, end: int) -> np.ndarray:
    """Read only the requested part of a history or future using a strided HDF5 slice."""
    frames = np.stack([f["pixels"][r+5*first:r+5*(end-1)+1:5] for r in roots])
    check(frames.shape[:2] == (len(roots), end-first) and frames.shape[-1] == 3
          and frames.dtype == np.uint8, "Unexpected RGB storage")
    return frames


def collect(home: Path, task: str, weights: list[int], directory: Path, verify: bool, smoke: bool) -> None:
    gpu = e1.bind_gpu()
    import eval as upstream
    import h5py
    import hdf5plugin  # noqa: F401
    from hydra import compose, initialize_config_dir
    from sdpa_policy import sdpa_kernel_context
    import stable_worldmodel as swm

    check(Path(upstream.__file__).resolve() == e1.REFERENCE/"eval.py", "Wrong model code")
    dataset = home/"datasets"/(TASKS[task]+".h5")
    receipt = read(home/"meta"/f"verified-{task}.json")
    with initialize_config_dir(version_base=None, config_dir=str(e1.REFERENCE/"config/eval")):
        cfg = compose(config_name=task, overrides=[f"cache_dir={home}"])
    processor = swm.policy.BasePolicy(transform={"pixels": upstream.img_transform(cfg)})
    dependencies = {k:v for k,v in e1.runtime_hashes().items() if k.endswith(".py")}
    dependencies.update({p.name:e1.sha256_file(p) for p in (Path(__file__), PROTOCOL)})
    directory.mkdir(parents=True, exist_ok=True)
    with h5py.File(dataset, "r", rdcc_nbytes=64*1024**2) as f:
        split, roots, actions, stats = inputs(f)
        m = BATCH if smoke else len(roots)
        models = {}
        for seed in weights:
            policy = e1.checkpoint(home, task, seed)
            net = swm.wm.utils.load_pretrained(policy).requires_grad_(False).eval().to("cuda")
            models[seed] = (net, e1.sha256_file(home/"checkpoints"/policy))
        outputs = {s:{k:[] for k in ("z", "one_step", "cold", "context")} for s in weights}
        hashes = []

        @torch.inference_mode()
        def encode(frames, model):
            count, steps = frames.shape[:2]
            imgs = frames.reshape(-1, *frames.shape[2:])
            chunks = []
            for first in range(0, len(imgs), BATCH):
                pixel = processor._prepare_info({"pixels":imgs[first:first+BATCH,None]})["pixels"]
                chunks.append(model.encode({"pixels":pixel.to("cuda")})["emb"][:, -1])
            return torch.cat(chunks).reshape(count, steps, -1)

        with torch.inference_mode(), sdpa_kernel_context("math"):
            for first in range(0, m, BATCH):
                part = slice(first, first+BATCH)
                x = read_pixels(f, roots[part], 0, 6)
                command = torch.as_tensor(actions[part], device="cuda")
                prefix = {}
                for s,(model, _) in models.items():
                    z = encode(x, model)
                    for key, tensor in forecast(model, z, command).items():
                        outputs[s][key].append(tensor.cpu().numpy())
                    prefix[s] = z
                # Fetch the five targets only after *all* model forecasts for this batch.
                y = read_pixels(f, roots[part], 6, 11)
                for s,(model, _) in models.items():
                    targets = encode(y, model)
                    outputs[s]["z"].append(torch.cat((prefix[s], targets), 1).cpu().numpy())
                hashes.append([digest(x), digest(y)])
                print(task, first+BATCH, "/", m, flush=True)
    for seed in weights:
        path = directory/f"{task}-s{seed}.npz"
        path_meta = path.with_suffix(".json")
        arrays = {k:np.concatenate(v) for k,v in outputs[seed].items()}
        arrays.update(actions=actions[:m], statistics=stats, starts=np.array(split.starts[:m]))
        metadata = {"scope":"conditional_history_only", "task":task, "train_seed":seed, "smoke":smoke,
                    "input_sha256":receipt["output"]["datasets/"+TASKS[task]+".h5"],
                    "weight_sha256":models[seed][1], "source_sha256":dependencies, "physical_gpu":gpu,
                    "images":hashes, "format":{k:[str(v.dtype), list(v.shape)] for k,v in arrays.items()},
                    "split":{k:digest(np.array(v)) for k,v in vars(split).items()},
                    "versions":{k:importlib.metadata.version(k) for k in ("torch","numpy","stable-worldmodel")},
                    "arrays":{k:digest(v) for k,v in arrays.items()}}
        check(all(np.isfinite(v).all() for v in arrays.values()), "Non-finite data")
        if verify or path.exists() or path_meta.exists():
            check(read(path_meta) == metadata, "Replay metadata mismatch")
            with np.load(path, allow_pickle=False) as saved:
                check(set(saved.files) == set(arrays) and all(np.array_equal(saved[k],v) for k,v in arrays.items()),
                      "Replay changed a forecast or a frame")
        else:
            with path.open("xb") as handle:
                np.savez_compressed(handle, **arrays)
            e1.write_json(path_meta, metadata)
        print(path_meta, metadata["arrays"]["z"][:16], flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--weights", nargs="+", type=int, choices=TRAIN, default=list(TRAIN))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--home", type=Path, default=e1.DEFAULT_HOME)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    os.environ.update(STABLEWM_HOME=str(args.home.resolve()), HF_HUB_OFFLINE="1", SDL_VIDEODRIVER="dummy")
    collect(args.home.resolve(), args.task, args.weights, args.out.resolve(), args.verify, args.smoke)


if __name__ == "__main__":
    main()
