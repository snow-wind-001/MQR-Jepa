"""Bind training-only PushT windows for isolated predictor and projection experiments."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_local_sources as allocation
from experiments.mqr_jepa_intact_eval import DEFAULT_HOME as HOME, sha256_file
from experiments.mqr_jepa_pusht_arrivals import DEV, save

CACHE = HOME/"cache/pusht-predictor"
OUT = DEV/"pusht-predictor"
PROTOCOL = ROOT/"analysis/mqr_jepa_predictor_clips_protocol.md"
SOURCE = HOME/"datasets/pusht_expert_train.h5"
PARTS = dict(fit=4096, probe=384, evaluation=372)
SEED = 86137
BATCH = 64


def allocate(pool: np.ndarray, lengths: np.ndarray, seed: int = SEED) -> np.ndarray:
    """One [episode, start] per distinct source, entirely inside its local 40-step window."""
    if (pool.ndim != 1 or lengths.ndim != 1 or not len(pool) or not np.issubdtype(pool.dtype, np.integer)
            or not np.issubdtype(lengths.dtype, np.integer) or len(np.unique(pool)) != len(pool)
            or (pool < 0).any() or (pool >= len(lengths)).any() or (lengths[pool] < 40).any()):
        raise ValueError("Expected unique, complete 40-step sources")
    rng = np.random.default_rng(seed)
    ordered = rng.permutation(np.sort(pool))
    starts = rng.integers(0, lengths[ordered]-39)
    return np.column_stack([ordered, starts]).astype(np.int64)


def blocks(actions: np.ndarray, offsets: np.ndarray, lengths: np.ndarray, windows: np.ndarray,
           mean: np.ndarray, std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct [B,8,10] normalized commands and the exact causal preceding command."""
    if (windows.ndim != 2 or windows.shape[1] != 2 or not np.issubdtype(windows.dtype, np.integer)
            or offsets.ndim != 1 or offsets.shape != lengths.shape or actions.shape[1:] != (2,)
            or np.any(windows < 0) or (windows[:, 0] >= len(lengths)).any()
            or mean.shape != (2,) or std.shape != (2,) or not np.isfinite([mean, std]).all()
            or np.any(std <= 0)):
        raise ValueError("Malformed history or normalizer")
    e, t = windows.T
    start = offsets[e]+t
    if (np.any(t+40 > lengths[e]) or np.any(start+40 > len(actions)) or np.any(offsets[e] < 0)):
        raise ValueError("Trajectory boundary crossed")
    index = start[:, None] + np.arange(-5, 40)
    # Restrict all reads before gathering, even if the returned rows will be padded.
    raw = actions[np.maximum(index, offsets[e, None])].copy()
    raw[index < offsets[e, None]] = 0.
    if np.isinf(raw).any() or np.isnan(raw[:, 5:40]).any():
        raise ValueError("Non-finite physical transition")
    y = ((np.nan_to_num(raw, nan=0.)-mean)/std).astype(np.float32).reshape(len(windows), 9, 10)
    return y[:, 1:].copy(), y[:, :-1].copy()


def batches() -> list[tuple[str, slice]]:
    """Never mix probe or evaluation clips into training files."""
    result, lo = [], 0
    for part, count in PARTS.items():
        for i in range(0, count, BATCH):
            result.append((f"{part}-{i//BATCH:03}", slice(lo+i, lo+min(i+BATCH, count))))
        lo += count
    return result


def array(path: Path, data: np.ndarray, verify: bool) -> str:
    """Preserve the first result, including type, shape and byte order."""
    expected = digest(data)
    if verify or path.exists():
        check(digest(np.load(path, allow_pickle=False, mmap_mode="r")) == expected, "Changed "+str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".pending")
        with temporary.open("wb") as fp:
            np.save(fp, data, allow_pickle=False)
        temporary.rename(path)
    return expected


def load(path: Path, signature: str) -> np.ndarray:
    data = np.load(path, allow_pickle=False)
    check(digest(data) == signature, "Unsigned or altered input "+str(path))
    return data


def metadata(f) -> tuple[dict, dict]:
    """Use the previous normalizer IDs only. No access to reserved control starts."""
    paths, spec, _ = allocation.prepare()
    pool = np.array(read(paths[allocation.DRAWS[0]])["splits"]["train"])
    lengths = f["ep_len"][:].ravel().astype(np.int64)
    offsets = f["ep_offset"][:].ravel().astype(np.int64)
    windows = allocate(pool, lengths)
    e, t = windows.T
    check(len(windows) == sum(PARTS.values()) == 4852 and spec["selected"] == 4800,
          "Wrong source allocation")
    ids = f["episode_idx"][:].ravel()
    times = f["step_idx"][:].ravel()
    starts = offsets[e]+t
    rows = starts[:, None]+np.arange(40)
    check((ids[rows] == e[:, None]).all() and (times[rows] == t[:, None]+np.arange(40)).all(),
          "Misaligned physical times")
    actions = f["action"][:]
    training = actions[np.isin(ids, e[:PARTS["fit"]])]
    training = training[~np.isnan(training).any(axis=1)]
    mean, std = training.mean(0), training.std(0, ddof=1)
    command, previous = blocks(actions, offsets, lengths, windows, mean, std)
    check(np.array_equal(command[:, :-1], previous[:, 1:]), "Inconsistent predecessor")
    return dict(seed=SEED, splits=PARTS, windows=windows.tolist(), allocation=spec,
                protocol=sha256_file(PROTOCOL), collector=sha256_file(Path(__file__)),
                metadata_sha256=[digest(x) for x in (lengths, offsets, ids, times)],
                normalization=dict(mean=mean.tolist(), std=std.tolist(), finite=len(training),
                                   sha256=digest(training), ddof=1)), dict(
                    starts=starts, command=command, previous=previous)


def prepare(verify: bool) -> None:
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(SOURCE, "r", rdcc_nbytes=96*2**20) as f:
        design, data = metadata(f)
        save(OUT/"clips.json", design, verify)
        states = f["state"][:]
        pixels = f["pixels"]
        check(pixels.shape[1:] == (224, 224, 3) and pixels.dtype == np.uint8, "Unexpected camera")
        samples = {}
        for key, group in batches():
            a = data["starts"][group]
            x = np.empty((len(a), 8, 224, 224, 3), dtype=np.uint8)
            for j, start in enumerate(a):
                x[j] = pixels[start:start+40][::5]
            s = states[a[:, None]+np.arange(0, 40, 5)]
            check(s.shape == (len(a), 8, 7) and np.isfinite(s).all(), "Invalid score-only targets")
            record = {"pixels": x, "state": s, "previous": data["previous"][group],
                      "command": data["command"][group]}
            samples[key] = {name: array(CACHE/name/(key+".npy"), values, verify)
                            for name, values in record.items()}
            print("Checked clips", key, len(a), flush=True)
    save(OUT/"raw.json", dict(design=sha256_file(OUT/"clips.json"), samples=samples), verify)
    print("Verified clips", len(design["windows"]), len(samples), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    prepare(parser.parse_args().verify)
