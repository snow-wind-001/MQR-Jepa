"""Commit closed-form Reacher offsets from published, already collected representations."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, executed, read
from analysis.mqr_jepa_intact_features import unpack
from analysis import mqr_jepa_reacher_control as original
from experiments import mqr_jepa_pusht_arrivals as files
from experiments.mqr_jepa_temporal_planes import store
from mqr.jepa import intact_frame as frame, terminal_probe as probe

FOLDER = files.DEV/"reacher-native"
PARENT = FOLDER/"native_control.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_terminal_probe_protocol.md"
OUTPUT = files.DEV/"reacher-terminal"/"offsets.json"
CACHE = files.DEFAULT_HOME/"cache/reacher-terminal"


def versions() -> dict:
    paths = (Path(__file__), PARENT, PROTOCOL, Path(probe.__file__), Path(frame.__file__), Path(original.__file__),
             ROOT/"analysis/mqr_jepa_intact_audit.py", ROOT/"analysis/mqr_jepa_intact_features.py",
             ROOT/"test_mqr_jepa_terminal_probe.py", ROOT/"experiments/mqr_jepa_temporal_planes.py")
    return {str(p.resolve().relative_to(ROOT)): files.sha256_file(p) for p in paths}


def statistics() -> np.ndarray:
    import h5py
    import hdf5plugin  # noqa: F401
    from sklearn.preprocessing import StandardScaler

    with h5py.File(files.DEFAULT_HOME/"datasets/reacher.h5") as f:
        pool = read(files.DEFAULT_HOME/"cache/dev-v2-reacher-400.json")["splits"]["train"]
        acts = f["action"][:][np.isin(f["ep_idx"][:].ravel(), pool)]
    estimator = StandardScaler().fit(acts[np.isfinite(acts).all(1)])
    return np.stack((estimator.mean_, estimator.scale_))


def inputs(weight: int, stats: np.ndarray) -> tuple:
    path = FOLDER/f"dev-reacher-s{weight}-e34031-identity.json"
    check(read(PARENT)["inputs"]["file_sha256"][path.name] == files.sha256_file(path), "Unverified sensor trace")
    identity = read(path)
    trace = identity["trace"]
    check(trace["action_statistics_sha256"] == digest(stats) and identity["split"] == "dev" and
          identity["task"] == "reacher" and identity["train_seed"] == weight, "Unexpected normalizer or task")
    ids = np.asarray(trace["solver_calls"][1]["slots"])
    x = unpack(trace["identity_latents"][0], 100)[ids]
    y = unpack(trace["identity_latents"][1], len(ids))
    a = executed(identity)[:25, ids].transpose(1, 0, 2)
    # The two forward batches have different sizes. Verify both input tensors
    # exactly against their assigned +25 RGB source, retaining both encodings.
    check(x.shape == y.shape == (len(ids), 7, 192), "Changed latent shape")
    return ids, x, y, a


def run(verify: bool) -> None:
    """Deterministic arithmetic on existing sensor traces. No model forward or training."""
    import eval as evaluator
    import stable_worldmodel as swm
    transform = evaluator.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))
    processor = swm.policy.BasePolicy(transform={"pixels": transform})
    sources = versions()
    stats = statistics()
    sigma = float(np.sqrt(np.square(stats[1]).mean()))
    CACHE.mkdir(exist_ok=True, parents=True)
    results = {}
    for w in TRAIN:
        ids, x, y, a = inputs(w, stats)
        raw = FOLDER/f"dev-reacher-s{w}-e34031-direct.json"
        direct = read(raw)
        trace = read(FOLDER/f"dev-reacher-s{w}-e34031-identity.json")["trace"]
        check(files.sha256_file(raw) == read(PARENT)["inputs"]["file_sha256"][raw.name] and
              trace["solver_calls"] == direct["trace"]["solver_calls"], "Unpaired tracked input")
        original.check_inputs(direct, processor)
        record = probe.corrections(*(torch.tensor(v, dtype=torch.double) for v in (x, y, a)), sigma)
        values = {k: v.numpy() for k, v in record.items()}
        check(all(np.isfinite(v).all() for v in values.values()), "Invalid readout")
        check(abs(values["offsets"].sum(2)).max() < 1.e-12, "Unbalanced torque")
        hashes = store(CACHE/f"s{w}.npz", values, verify)
        results[str(w)] = dict(slots=ids.tolist(), arrays=hashes, goal_drift=float(abs(x[:, 1]-y[:, 1]).max()))
    check(sources == versions(), "Probe definition changed")
    files.save(OUTPUT, dict(code=sources, methods=list(probe.ARMS), scale=stats.tolist(), records=results), verify)
    print("Verified terminal proposals", sum(len(r["slots"]) for r in results.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
