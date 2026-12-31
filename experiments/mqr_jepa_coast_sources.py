"""Prepare disjoint camera pairs and causal histories for the Reacher velocity study."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_temporal_counts import signed
from experiments import mqr_jepa_secant_inputs as previous
from experiments.mqr_jepa_hidden_velocity import seal

BASE = previous.OUT.parent/"coast"
HOME = previous.HOME
CACHE = HOME/"cache/coast"
SOURCE = HOME/"datasets/reacher.h5"
COUNT = {"fit": 1536, "dev": 1536, "confirm": 3072, "pilot": 96}
BATCH, SEED = 32, 931271
sha = previous.sha


def paths(pilot: int) -> tuple[Path, Path]:
    cache = CACHE/(f"pilot{pilot}" if pilot else "native")
    return (cache if pilot else BASE), cache


def split(pool: np.ndarray, lengths: np.ndarray, forbidden: set[int]) -> dict:
    """Assign one origin per available source and never resample on observed outcomes."""
    check(pool.ndim == 2 and pool.shape[1] == 2 and (pool[:, 1] == -1).all()
          and len(set(pool[:, 0])) == len(pool) and (pool[:, 0] >= 0).all()
          and (pool[:, 0] < len(lengths)).all(), "Invalid Reacher pool")
    allowed = np.asarray(sorted(set(pool[:, 0])-forbidden), dtype=np.int64)
    check(len(allowed) >= sum(COUNT.values()) and np.all(lengths[allowed] > 25),
          "Insufficient valid source trajectories")
    rng = np.random.default_rng(SEED)
    ids = rng.permutation(allowed)
    offsets = rng.integers(0, lengths[ids]-25)
    result, start = {}, 0
    for name, size in COUNT.items():
        sl = slice(start, start+size)
        result[name] = np.stack([ids[sl], offsets[sl]], 1)
        start += size
    return result


def approved(lengths: np.ndarray) -> tuple[dict, dict]:
    task = "reacher"
    pool = previous.pool(task, lengths)
    earlier = previous.allocate(pool, lengths, task, False)
    extra = previous.allocate(pool, lengths, task, True)
    exclude = set(np.r_[earlier[:, 0], extra[:, 0]])
    check(len(exclude) == 1936 and read(previous.OUT/task/"inputs/design.json")["origins"]
          == earlier.tolist(), "Prior development grid changed")
    records = {}
    route = BASE.parents[1]
    for tag in ("e1_temporal", "e5_causal"):
        for gl in ("mesa", "nvidia"):
            path = route/tag/gl/"audit-reacher.json"
            ids = {e for b in signed(path)["cells"].values() for e, _ in b["starts"]}
            check(len(ids) == 294 and ids.isdisjoint(pool[:, 0]), "Public evaluation in training pool")
            exclude.update(ids)
            records[f"{tag}-{gl}"] = sha(path)
    clear = previous.CLEAR/"reacher.json"
    exclude.update(e for v in read(clear)["manifests"].values() for e, _ in v["starts"])
    decision = route/"hidden_velocity/table.json"
    check(all(signed(decision)["investigate"][f"{v}-reacher"] for v in ("e1", "e5")),
          "No independent indication that joint velocity matters")
    records.update(clear=sha(clear), prior=sha(decision), excluded=digest(np.asarray(sorted(exclude))))
    return split(pool, lengths, exclude), records


def blocks(pilot: int) -> list[tuple[str, str, int, slice]]:
    parts = ("pilot",) if pilot else ("fit", "dev")
    return [(f"{p}-{i:03}", p, TRAIN[i % len(TRAIN)], slice(i*BATCH, (i+1)*BATCH))
            for p in parts for i in range(COUNT[p]//BATCH)]


def design(pilot: int, lengths: np.ndarray) -> dict:
    parts, records = approved(lengths)
    files = [Path(__file__), Path(previous.__file__), ROOT/"experiments/mqr_jepa_hidden_velocity.py",
             ROOT/"analysis/mqr_jepa_coast_sources_protocol.md", ROOT/"analysis/mqr_jepa_coast_sources.py",
             ROOT/"test_mqr_jepa_coast_sources.py", *previous.manifests("reacher")]
    return dict(pilot=pilot, seed=SEED, allocation={k:digest(v) for k, v in parts.items()},
                origins={k:parts[p][s].tolist() for k, p, w, s in blocks(pilot)},
                weights={k:w for k, p, w, s in blocks(pilot)}, scale=previous.stats("reacher").tolist(),
                history=5, horizon=25, excluded=records, lengths=digest(lengths),
                files={str(p.relative_to(ROOT)):sha(p) for p in files})


def inputs(f, starts: list) -> dict:
    """Expose only archive pictures and commands at negative relative times."""
    first, target, history = previous.visible(f, starts, 2)
    check(first.shape == target.shape == (len(starts), 224, 224, 3)
          and first.dtype == target.dtype == np.uint8 and np.isfinite(history).all(),
          "Unexpected observation format")
    return dict(rgb=first, goal=target, history=history)


def load(cache: Path, signatures: dict) -> dict:
    return {k:previous.clips.load(cache/(k+".npy"), v) for k, v in signatures.items()}


def put(cache: Path, arrays: dict, verify: bool) -> dict:
    return {k:previous.clips.array(cache/(k+".npy"), v, verify) for k, v in arrays.items()}


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    check(args.pilot >= 0, "Negative pilot")
    return args


def collect(args: argparse.Namespace) -> None:
    folder, cache = paths(args.pilot)
    folder = folder/"observations"
    with h5py.File(SOURCE, "r", swmr=True, rdcc_nbytes=64 << 20) as data:
        spec = design(args.pilot, data["ep_len"][:].astype(np.int64))
        seal(folder/"design.json", spec, False)
        batches = {}
        for key, starts in spec["origins"].items():
            batches[key] = put(cache/"observations"/key, inputs(data, starts), args.verify)
            print("Submitted Reacher views", key, flush=True)
    seal(folder/"submitted.json", dict(design=sha(folder/"design.json"), batches=batches), args.verify)


if __name__ == "__main__":
    collect(options())
