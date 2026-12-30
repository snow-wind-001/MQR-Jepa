"""Register progress gating, with a new disjoint PushT development sample."""
from __future__ import annotations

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
from experiments import mqr_jepa_intact_reset as reset
from mqr.jepa import intact_ring as base
from mqr.jepa.intact_progress import MODES, ProgressConfig, ProgressMixin, source_hashes

DRAWS = (32303, 32309, 32317, 32321, 32323, 32327)
POOL_SEED = 51231


def fresh_pools(lengths: np.ndarray, previous: dict) -> dict[int, dict]:
    """Split by full source trajectories and share one scaler across all six draws."""
    if lengths.ndim != 1 or len(previous["test"]) != 400:
        raise ValueError("Expected the original PushT development manifest")
    available = np.intersect1d(np.flatnonzero(lengths > 25), previous["train"])
    selected = np.random.default_rng(POOL_SEED).choice(available, 100 * len(DRAWS), replace=False)
    train = np.setdiff1d(previous["train"], selected)
    if not len(train) or np.intersect1d(selected, previous["val"] + previous["test"]).size:
        raise ValueError("Cannot separate progress and earlier evaluation trajectories")
    result = {}
    for draw, batch in zip(DRAWS, selected.reshape(len(DRAWS), 100)):
        other = np.setdiff1d(np.arange(len(lengths)), np.union1d(train, batch))
        result[draw] = {"train": train.tolist(), "test": sorted(batch.tolist()), "val": other.tolist()}
    return result


def manifests(home: Path, prior: Path) -> dict[int, Path]:
    import h5py
    import hdf5plugin  # noqa: F401

    data = json.loads(prior.read_text())
    with h5py.File(home / "datasets/pusht_expert_train.h5", "r") as f:
        lengths = f["ep_len"][:].ravel().astype(np.int64)
    if (data["episode_lengths_sha256"] != sha256(lengths.tobytes()).hexdigest()
            or data["dataset_name"] != "pusht_expert_train" or data["seed"] != 51211):
        raise ValueError("Incorrect development partition")
    paths = {}
    for draw, split in fresh_pools(lengths, data["splits"]).items():
        path = home / "cache" / f"progress-pusht-{draw}.json"
        obj = {**data, "seed": POOL_SEED, "splits": split}
        if path.exists():
            if json.loads(path.read_text()) != obj:
                raise ValueError("Changed progress manifest")
        else:
            e1.write_json(path, obj)
        paths[draw] = path
    return paths


def config(*, mode: str, gain: float, harmonic: float, steer_intent: bool,
           steer_prediction: bool) -> ProgressConfig:
    if not (steer_intent and steer_prediction):
        raise ValueError("Progress gates both uses of the fitted rotation")
    return ProgressConfig(mode, gain, harmonic)


@contextmanager
def registered():
    """Never change official selection or the upstream reset and action contract."""
    original = e1.run_cell
    initial = source_hashes()
    pools = {}

    def dispatch(evaluator, args, task, train_seed, seed, mode, policy, manifest, pairs, uuid):
        if task == "pusht" and args.split == "dev" and seed in DRAWS:
            if args.n_dev != 100:
                raise ValueError("Each progress draw uses exactly 100 new trajectories")
            if not pools:
                pools.update(manifests(args.home, manifest))
            manifest = pools[seed]
        inputs = (evaluator, args, task, train_seed, seed, mode, policy, manifest, pairs, uuid)
        if mode not in MODES:
            return original(*inputs)
        if initial != source_hashes():
            raise RuntimeError("Progress source changed")
        with patch.object(base, "RingConfig", config), patch.object(base, "DirectRingMixin", ProgressMixin):
            row = original(*inputs)
        if initial != source_hashes() or row["adapter"]["sources"] != initial:
            raise RuntimeError("Changed progress implementation")
        return row

    with patch.object(e1, "MODES", e1.MODES + MODES), patch.object(e1, "run_cell", dispatch):
        yield


if __name__ == "__main__":
    with reset.registered(), registered():
        e1.main()
