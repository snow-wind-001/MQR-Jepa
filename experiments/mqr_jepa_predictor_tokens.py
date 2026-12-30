"""Validate HDF5 clip semantics and re-encode pre-projector PushT tokens, without gradients."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_visual_plans import solve
from experiments import mqr_jepa_predictor_clips as clips
from experiments import mqr_jepa_intact_eval as e1

OUT = clips.OUT/"tokens.json"
MICRO = 4


def preprocess() -> tuple:
    import eval as evaluator
    import utils as reference
    check(Path(reference.__file__).resolve() == e1.REFERENCE/"utils.py", "Wrong upstream helpers")
    transform = evaluator.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))
    processor = evaluator.swm.policy.BasePolicy(transform={"pixels": transform})
    return reference.get_img_preprocessor("pixels", "pixels", 224), processor


def images(x: np.ndarray, pre, processor) -> torch.Tensor:
    """Compare training and evaluation transforms before any neural execution."""
    rgb = x.reshape(-1, 224, 224, 3)
    train = pre({"pixels": torch.from_numpy(rgb).permute(0, 3, 1, 2)})["pixels"]
    test = processor._prepare_info({"pixels": rgb[:, None]})["pixels"][:, 0]
    check(train.shape == (len(rgb), 3, 224, 224) and torch.equal(train, test),
          "Different color normalization or spatial processing")
    return test.contiguous().reshape(len(x), 8, 3, 224, 224)


def confirm_dataset(design: dict, raw: dict, pre, processor) -> list:
    """Use the reference sequence loader on boundary cases and each shard's first sample."""
    import stable_pretraining as spt
    from stable_worldmodel.data.formats.hdf5 import HDF5Dataset
    from utils import PreviousActionDataset, get_column_normalizer, get_column_stats

    ds = HDF5Dataset(path=clips.SOURCE, frameskip=5, num_steps=8, keys_to_load=["pixels", "action"],
                     keys_to_cache=["action"])
    ids = np.asarray(design["windows"][:clips.PARTS["fit"]], dtype=np.int64)[:, 0]
    mu, sd = get_column_stats(ds, "action", episode_ids=np.sort(ids))
    scale = design["normalization"]
    check(mu.view(-1).tolist() == scale["mean"] and sd.view(-1).tolist() == scale["std"],
          "Original sample statistics disagree")
    norm = get_column_normalizer(ds, "action", "action", stats=(mu, sd), raw_nan_value=0.)
    ds.transform = spt.data.transforms.Compose(pre, norm)
    dataset = PreviousActionDataset(ds, mu, sd)
    offsets = np.cumsum(np.maximum(ds.lengths.astype(np.int64)-39, 0))
    checked = []
    for key, group in clips.batches():
        batch = raw["samples"][key]
        x, a, p = (clips.load(clips.CACHE/name/(key+".npy"), batch[name])
                   for name in ("pixels", "command", "previous"))
        for i, (ep, t) in enumerate(design["windows"][group]):
            if i and t >= 5:
                continue
            index = (int(offsets[ep-1]) if ep else 0)+t
            actual = dataset[index]
            check(tuple(ds.clip_indices[index]) == (ep, t)
                  and torch.equal(actual["action"], torch.from_numpy(a[i]))
                  and torch.equal(actual["previous_action"], torch.from_numpy(p[i]))
                  and torch.equal(actual["pixels"], images(x[i:i+1], pre, processor)[0]),
                  "Different reference block, image or preceding history")
            checked.append([ep, t])
    return checked


@torch.inference_mode()
def confirm_direct(model, x: torch.Tensor, previous: np.ndarray, z: np.ndarray) -> dict:
    """Reapply projector to the very CLS used at deployment and rebuild 5 commands."""
    captured = []

    def grab(_, args, result):
        captured.append((args[0].detach().clone(), result.detach().clone()))

    hook = model.projector.register_forward_hook(grab)
    try:
        original = model.get_action(dict(pixels=x[:, :1], goal=x[:, 5:6],
                                          action=torch.from_numpy(previous[:, :1])), horizon=5)
    finally:
        hook.remove()
    check(len(captured) == 2 and all(torch.equal(model.projector(c), value) for c, value in captured),
          "Pre-projection CLS did not reproduce embeddings")
    base = torch.stack([o for _, o in captured], 1).cpu().numpy()
    path = np.zeros((len(base), 7, 192), dtype=np.float32)
    path[:, :2] = base
    rebuilt, _ = solve(model, path, previous[:, :1])
    delta = float(np.abs(base-z[:, [0, 5]]).max())
    check(np.array_equal(rebuilt, original.cpu().numpy()) and delta < 2.e-5, "Direct replay mismatch")
    return dict(actions=digest(rebuilt), cls=[digest(a.cpu().numpy()) for a, _ in captured],
                microbatch_max_delta=delta)


@torch.inference_mode()
def encode(model, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Return the exact CLS inputs and matching outputs of the frozen projector."""
    inputs = []

    def grab(_, args):
        inputs.append(args[0].detach().clone())

    hook = model.projector.register_forward_pre_hook(grab)
    try:
        old = model.encode(dict(pixels=x))["emb"]
    finally:
        hook.remove()
    check(len(inputs) == 1 and tuple(old.shape) == (len(x), 8, 192)
          and torch.equal(old, model.projector(inputs[0]).reshape_as(old)),
          "Wrong projector boundary")
    return inputs[0].reshape_as(old).cpu().numpy(), old.cpu().numpy()


def records() -> tuple[dict, dict]:
    import h5py
    import hdf5plugin  # noqa: F401

    design = read(clips.OUT/"clips.json")
    raw = read(clips.OUT/"raw.json")
    check(design["collector"] == e1.sha256_file(Path(clips.__file__))
          and design["protocol"] == e1.sha256_file(clips.PROTOCOL)
          and raw["design"] == e1.sha256_file(clips.OUT/"clips.json")
          and set(raw["samples"]) == {key for key, _ in clips.batches()}, "Invalid clip receipt")
    paths = [clips.HOME/"cache"/f"local-split-pusht-{d}.json" for d in clips.allocation.DRAWS]
    pool = np.array(read(paths[0])["splits"]["train"])
    excluded = np.concatenate([read(p)["splits"]["test"] for p in paths])
    with h5py.File(clips.SOURCE, "r") as f:
        lengths = f["ep_len"][:].astype(np.int64)
    rng = np.random.default_rng(86137)
    ids = rng.permutation(np.sort(pool))
    offsets = rng.integers(0, lengths[ids]-39)
    check(design["splits"] == dict(fit=4096, probe=384, evaluation=372)
          and len(ids) == len(np.unique(ids)) == 4852 and len(np.unique(excluded)) == 4800
          and not np.intersect1d(ids, excluded).size
          and np.column_stack((ids, offsets)).tolist() == design["windows"],
          "Predictor source assignments changed or overlap control sources")
    return design, raw


@torch.inference_mode()
def cached_replay(model, weight: int, key: str, entry: dict, u: torch.Tensor, p: np.ndarray) -> dict:
    """Read the saved CLS bytes and compare plans, including encoder batch-size effects."""
    folder = clips.CACHE/str(weight)
    cls, original = (clips.load(folder/k/(key+".npy"), entry[k]) for k in ("cls", "original"))
    c = torch.from_numpy(cls[:len(u)]).to("cuda:0")
    z = model.projector(c.flatten(0, 1)).reshape_as(c).cpu().numpy()
    check(np.array_equal(original[:len(u)], z), "Cached CLS changed projected features")
    direct = model.get_action(dict(pixels=u[:, :1], goal=u[:, 5:6],
                                   action=torch.from_numpy(p[:len(u), :1])), horizon=5).cpu().numpy()
    path = np.zeros((len(z), 7, 192), dtype=np.float32)
    path[:, :2] = z[:, [0, 5]]
    replay, _ = solve(model, path, p[:len(u), :1])
    err = float(np.abs(replay-direct).max())
    check(np.isfinite(err) and err < 1.e-4, "Cache cannot reproduce original command scale")
    return dict(rows=len(z), exact=int(np.all(replay == direct, axis=(1, 2)).sum()),
                max_abs=err, actions=digest(replay), direct=digest(direct))


def run(verify: bool, pilot: bool) -> None:
    import eval as evaluator
    from sdpa_policy import sdpa_kernel_context

    gpu = e1.bind_gpu()
    design, raw = records()
    pre, processor = preprocess()
    controls = confirm_dataset(design, raw, pre, processor)
    gc.collect()
    print("Checked upstream loader", len(controls), flush=True)
    summary = dict(gpu=gpu, loader=controls, micro=MICRO, weights={},
                   raw=e1.sha256_file(clips.OUT/"raw.json"),
                   code={**e1.runtime_hashes(), "collection": e1.sha256_file(Path(__file__)),
                         "solve": e1.sha256_file(ROOT/"analysis/mqr_jepa_visual_plans.py")})
    with sdpa_kernel_context("math"):
        for weight in TRAIN:
            policy = e1.checkpoint(clips.HOME, "pusht", weight)
            model = evaluator.swm.wm.utils.load_pretrained(policy).requires_grad_(False).eval().to("cuda:0")
            panel = dict(weights=e1.sha256_file(clips.HOME/"checkpoints"/policy), samples={})
            for key, _ in clips.batches():
                src = raw["samples"][key]
                x = clips.load(clips.CACHE/"pixels"/(key+".npy"), src["pixels"])
                p = clips.load(clips.CACHE/"previous"/(key+".npy"), src["previous"])
                buffers = []
                for j in range(0, len(x), MICRO):
                    u = images(x[j:j+MICRO], pre, processor).to("cuda:0")
                    c, z = encode(model, u)
                    if not j:
                        controls = confirm_direct(model, u, p[:len(u)].copy(), z)
                        probe_input = u
                    buffers.append((c, z))
                if pilot:
                    print("Checked first encoder panel", key, weight, controls, flush=True)
                    return
                entry = {}
                for name, parts in zip(("cls", "original"), zip(*buffers), strict=True):
                    values = np.concatenate(parts)
                    check(values.dtype == np.float32 and np.isfinite(values).all(), "Malformed features")
                    entry[name] = clips.array(clips.CACHE/str(weight)/name/(key+".npy"), values, verify)
                cache = cached_replay(model, weight, key, entry, probe_input, p)
                check(cache["direct"] == controls["actions"], "Different live replay")
                panel["samples"][key] = dict(**entry, direct=controls, cached=cache)
                print("Checked tokens", weight, key, flush=True)
            summary["weights"][str(weight)] = panel
            del model
            gc.collect()
            torch.cuda.empty_cache()
    clips.save(OUT, summary, verify)
    print("Verified pre-projection tokens", len(summary["weights"]), len(design["windows"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.verify, args.pilot)
