"""Paired source transition controls for the v4 outcome study, state inputs only.

This diagnostic uses the same training data, updates, minibatches, losses and
common tensor initialization as the locked source. It never trains on a target
episode. The unmodified branch must replay the original first seed exactly.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.mqr_jepa_outcome_validation import DEFAULT
from experiments import mqr_jepa_outcome_control as study
from mqr.jepa.grow_world_model import (
    BALANCED_BASE_KWARGS, MQRJEPAGrowConfig, MQRJEPAGrowWorldModel, collate_full_trajectories,
)


TRAINED = ("free", "identity")


def file_hash() -> str:
    return sha256(Path(__file__).read_bytes()).hexdigest()


@torch.no_grad()
def lock_rotation(model: MQRJEPAGrowWorldModel) -> None:
    """Force Q_t=I on the original ring only. Preserve the reset, write and leak gates."""
    ring = model.rings[0]
    for tensor in (ring.base_rot, ring.rot_head.weight, ring.rot_head.bias):
        tensor.zero_().requires_grad_(False)


def initialize(cfg: MQRJEPAGrowConfig, mode: str, seed: int) -> MQRJEPAGrowWorldModel:
    """Initialize all shared parameters identically even when transition sizes differ."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    ordinary = MQRJEPAGrowWorldModel(cfg)
    if mode == "joint":
        return ordinary
    if mode == "identity":
        lock_rotation(ordinary)
        return ordinary
    if mode != "free":
        raise ValueError("Unknown source model")
    with torch.random.fork_rng(devices=[]):
        other = MQRJEPAGrowWorldModel(replace(cfg, non_orthogonal=True))
    shared = {k: v for k, v in ordinary.state_dict().items()
              if k in other.state_dict() and k != "rings.0.base_rot"}
    status = other.load_state_dict(shared, strict=False)
    if set(status.missing_keys) != {"rings.0.base_rot", "rings.0.free_transition.weight",
                                    "rings.0.free_mod.weight", "rings.0.free_mod.bias"}:
        raise RuntimeError("Unexpected differences in base architecture")
    return other


def _fit(training: list, cfg: MQRJEPAGrowConfig, mode: str, seed: int) -> MQRJEPAGrowWorldModel:
    """Mirror train_grow_world_model's state path to control the model initialization."""
    recipe = study.SOURCE
    model = initialize(replace(cfg, **BALANCED_BASE_KWARGS), mode, seed).to("cuda:0")
    opt = torch.optim.AdamW(model.parameters(), lr=recipe.base_lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=recipe.base_train_steps, eta_min=recipe.base_lr * .05)
    data = collate_full_trajectories(training, action_dim=cfg.action_dim, device=torch.device("cuda:0"))
    if len(training) <= recipe.base_batch_size or not (data["ctrl_starts"] > 0).any():
        raise RuntimeError("Expected nonempty staging histories and subsampled batches")
    rng = torch.Generator(device="cuda:0").manual_seed(seed + 137)
    model.train()
    for _ in range(recipe.base_train_steps):
        opt.zero_grad()
        idx = torch.randint(0, len(training), (recipe.base_batch_size,), generator=rng, device="cuda:0")
        loss, _ = model.compute_online_window_loss(
            data["obs_seq"][idx], data["act_seq"][idx], data["goal_obs"][idx],
            valid_mask=data["valid_mask"][idx], control_mask=data["control_mask"][idx],
            detach_encoder_to_rings=False)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
        schedule.step()
    model.cfg = replace(cfg, non_orthogonal=(mode == "free"))
    return model.cpu().eval()


def _key(mode: str, meta: dict) -> str:
    payload = [mode, meta["key"], meta["state_file_sha256"], file_hash()]
    return sha256(json.dumps(payload).encode()).hexdigest()


def _path(cache: Path, mode: str, meta: dict) -> Path:
    return cache / f"transition_{mode}_{meta['seed']}_{_key(mode, meta)[:16]}.pt"


def load(cache: Path, mode: str, meta: dict) -> tuple[MQRJEPAGrowWorldModel, dict]:
    """Load the source ablation, validating its parent and training protocol."""
    path = _path(cache, mode, meta)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["key"] != _key(mode, meta) or saved["gpu"] != meta["gpu_uuid"]
            or saved["config"] != dict(meta["config"], non_orthogonal=(mode == "free"))):
        raise ValueError("Incompatible source model")
    model = MQRJEPAGrowWorldModel(MQRJEPAGrowConfig(**saved["config"]))
    model.load_state_dict(saved.pop("state"))
    if mode == "identity":
        r = model.rings[0]
        if any(t.count_nonzero() for t in (r.base_rot, r.rot_head.weight, r.rot_head.bias)):
            raise RuntimeError("Identity transition changed")
    saved["sha256"] = sha256(path.read_bytes()).hexdigest()
    return model.eval().requires_grad_(False), saved


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", required=True, type=Path)
    p.add_argument("--directory", type=Path, default=DEFAULT)
    args = p.parse_args()
    plan = json.loads((args.directory / "protocol.json").read_text())
    seeds = plan["seeds"]
    study.check_seeds(seeds)
    if tuple(seeds) != study.REPLICATION or study._file_hashes() != plan["files"]:
        raise RuntimeError("Use the recorded replication group")
    torch.set_num_threads(1)
    gpu = study._pin_gpu_zero()
    source_hash = file_hash()
    for seed in seeds:
        training = study.source_stream(seed)
        joint, meta = study.load_source(seed, args.cache_dir, "cuda:0", study.source_view(training))
        if gpu != meta["gpu_uuid"]:
            raise RuntimeError("Source and challenger must use physical GPU 0")
        if seed == seeds[0]:
            match = _fit(training, joint.cfg, "joint", seed)
            if not all(torch.equal(v, match.state_dict()[k]) for k, v in joint.state_dict().items()):
                raise RuntimeError("Could not reproduce the unmodified source")
            print("[training replay]", seed, "all tensors identical", flush=True)
        for mode in TRAINED:
            path = _path(args.cache_dir, mode, meta)
            if not path.exists():
                start = time.perf_counter()
                fitted = _fit(training, joint.cfg, mode, seed)
                seconds = time.perf_counter() - start
                if file_hash() != source_hash:
                    raise RuntimeError("Training protocol changed")
                result = dict(key=_key(mode, meta), config=asdict(fitted.cfg), gpu=gpu,
                              trainable=fitted.parameter_count(trainable_only=True),
                              seconds=seconds, state=fitted.state_dict())
                tmp = path.with_suffix(f".{os.getpid()}.tmp")
                torch.save(result, tmp)
                tmp.replace(path)
            _, info = load(args.cache_dir, mode, meta)
            print("[source]", seed, mode, info["trainable"], f"{info['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
