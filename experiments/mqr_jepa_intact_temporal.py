"""Disjoint PushT development for time-weighted and amplitude-aware corrections.

Use the existing paired reset, original evaluator and progress controls.
Do not allow official draws or cross-batch updates through this entrypoint.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_progress as progress
from experiments import mqr_jepa_intact_reset as reset
from mqr.jepa import intact_ring, intact_temporal as temporal

DRAWS = (32501, 32603, 32707, 32813, 32917, 33023)
SPLIT = 51247
ARMS = ("direct", "identity", "progress_ring", "progress_swap", "progress_sum", *temporal.MODES)
SMOKE = (32171,)
DIAGNOSTICS = dict(strict="03fe4b1a24a9515678bbd97d392a46e4d1077244213f146c2ddeee64c10f32e6",
                   moderate="3cb9b1b3d2390b60372e114e4329b34a0cbcd4043b103e60febd0e61614fd4fc")
OUTPUT = ROOT/"analysis/results/mqr_jepa_v4/route_a/e1_development/pusht-temporal"


def masks(lengths: np.ndarray, previous: dict, extra: set[int]) -> dict[int, dict]:
    """Split by source. Never choose near-duplicate offsets from the same episode."""
    batches = progress.fresh_pools(lengths, previous)
    train = np.setdiff1d(next(iter(batches.values()))["train"], sorted(extra))
    valid = np.intersect1d(train, np.flatnonzero(lengths > 25))
    selected = np.random.default_rng(SPLIT).choice(valid, (len(DRAWS), 100), replace=False)
    train = np.setdiff1d(train, selected)
    if not len(train):
        raise ValueError("Empty normalization set")
    out = {}
    for draw, group in zip(DRAWS, selected, strict=True):
        rest = np.setdiff1d(np.arange(len(lengths)), np.union1d(train, group))
        out[draw] = {"train": train.tolist(), "test": sorted(group.tolist()), "val": rest.tolist()}
    return out


def manifests(home: Path, prior: Path) -> dict[int, Path]:
    import h5py
    import hdf5plugin  # noqa: F401

    data = json.loads(prior.read_text())
    with h5py.File(home/"datasets/pusht_expert_train.h5", "r") as f:
        lengths = f["ep_len"][:].ravel().astype(np.int64)
    if (data["episode_lengths_sha256"] != sha256(lengths.tobytes()).hexdigest()
            or data["dataset_name"] != "pusht_expert_train" or data["seed"] != 51211):
        raise ValueError("Changed PushT base manifest")
    extra = set()
    for level, digest in DIAGNOSTICS.items():
        check = home/"cache"/f"temporal-exclude-{level}.json"
        if e1.sha256_file(check) != digest:
            raise ValueError("Different interface exclusions")
        paths = [home/"CLEAR-LeWM/manifests/v0.8/pusht"/f"{level}-seed{s}-n100.json"
                 for s in (0, 1, 42)]
        extra.update(p["episode_id"] for f in (check, *paths) for p in json.loads(f.read_text())["pairs"])
    result = {}
    for draw, split in masks(lengths, data["splits"], extra).items():
        path = home/"cache"/f"temporal-pusht-{draw}.json"
        obj = {**data, "seed": SPLIT, "splits": split}
        if path.exists():
            if json.loads(path.read_text()) != obj:
                raise ValueError("Existing partition differs")
        else:
            e1.write_json(path, obj)
        result[draw] = path
    return result


def config(*, mode: str, gain: float, harmonic: float, steer_intent: bool,
           steer_prediction: bool) -> temporal.TemporalConfig:
    if not steer_intent or not steer_prediction:
        raise ValueError("Both inverse intent and forward prediction are required")
    return temporal.TemporalConfig(mode, gain, harmonic, temporal.versions())


@contextmanager
def registered(smoke: bool = False):
    """Keep development partitions outside the physical reset capture context."""
    original, pools = e1.run_cell, {}
    initial = temporal.versions()

    def dispatch(evaluator, args, task, train_seed, seed, mode, policy, manifest, pairs, uuid):
        if (args.split != "dev" or task != "pusht" or seed not in (SMOKE if smoke else DRAWS)
                or args.n_dev != (12 if smoke else 100) or args.actuator != "nominal" or mode not in ARMS
                or train_seed not in ((3072,) if smoke else e1.TRAINING_SEEDS)):
            raise ValueError("Temporal development only")
        if initial != temporal.versions():
            raise RuntimeError("Changed source")
        if not smoke:
            if not pools:
                pools.update(manifests(args.home, manifest))
            manifest = pools[seed]
        target = args.out/f"dev-pusht-s{train_seed}-e{seed}-{mode}.json"
        if target.exists():
            row = json.loads(target.read_text())
            reset.validate(row)
            if (row["manifest_sha256"] != e1.sha256_file(manifest)
                    or row["script_sha256"] != e1.sha256_file(Path(e1.__file__))
                    or (row["task"], row["mode"], row["eval_seed"], row["train_seed"], row["n_eval"])
                    != (task, mode, seed, train_seed, args.n_dev)
                    or (mode in temporal.MODES and row["adapter"]["sources"] != initial)):
                raise ValueError(f"Incompatible saved cell {target.name}")
            return row
        print("TEMPORAL", train_seed, seed, mode, flush=True)
        inputs = (evaluator, args, task, train_seed, seed, mode, policy, manifest, pairs, uuid)
        if mode not in temporal.MODES:
            return original(*inputs)
        with patch.object(intact_ring, "RingConfig", config), patch.object(
                intact_ring, "DirectRingMixin", temporal.TemporalMixin):
            row = original(*inputs)
        if row["adapter"]["sources"] != initial or temporal.versions() != initial:
            raise RuntimeError("Temporal source drift")
        return row

    with patch.object(e1, "MODES", e1.MODES+temporal.MODES), patch.object(e1, "run_cell", dispatch):
        yield


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", type=Path, help="Output directory for 12 existing development starts only")
    p.add_argument("--train", type=int, choices=e1.TRAINING_SEEDS)
    p.add_argument("--draw", nargs="+", type=int, choices=DRAWS)
    args = p.parse_args()
    smoke = args.smoke is not None
    if smoke and (args.train is not None or args.draw or args.smoke.resolve() == OUTPUT.resolve()):
        p.error("Separate smoke output and arguments required")
    folder = args.smoke if smoke else OUTPUT
    weights = [3072] if smoke else ([args.train] if args.train is not None else e1.TRAINING_SEEDS)
    draws = SMOKE if smoke else (args.draw or DRAWS)
    if len(set(draws)) != len(draws):
        p.error("Repeated development draw")
    cmd = [__file__, "--tasks", "pusht", "--train-seeds", *map(str, weights), "--eval-seeds",
           *map(str, draws), "--n-dev", "12" if smoke else "100", "--modes", *ARMS, "--out", str(folder)]
    # The parent validates GPU identity before the first CUDA operation.
    # Its own nested loops handle all weights and draws with a single bind.
    with patch.object(sys, "argv", cmd), progress.registered(), reset.registered(), registered(smoke):
        e1.main()


if __name__ == "__main__":
    main()
