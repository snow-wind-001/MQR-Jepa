"""Collect two consecutive 25-step segments from previously allocated training sources."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Protocol
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_predictor_clips as clips
from experiments.mqr_jepa_intact_eval import sha256_file

PROTOCOL = ROOT/"analysis/mqr_jepa_innovation_inputs_protocol.md"
OUT = clips.OUT/"innovation"
CACHE = clips.CACHE/"innovation"
PARTS = dict(fit=4075, probe=381, evaluation=371)
MOVED = dict(fit=619, probe=54, evaluation=59)


def extend(windows: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Keep original order, dropping short episodes and moving only late starts back."""
    if (windows.ndim != 2 or windows.shape[1] != 2 or lengths.ndim != 1
            or not all(np.issubdtype(a.dtype, np.integer) for a in (windows, lengths))
            or (windows < 0).any() or (windows[:, 0] >= len(lengths)).any()
            or len(np.unique(windows[:, 0])) != len(windows)):
        raise ValueError("Expected a single previous window per source")
    size = lengths[windows[:, 0]].astype(np.int64)
    if (windows[:, 1] > size-40).any():
        raise ValueError("Invalid original source")
    keep = size >= 51
    selected = windows[keep].copy()
    start = np.minimum(selected[:, 1], size[keep]-51)
    moved = int(np.count_nonzero(start != selected[:, 1]))
    selected[:, 1] = start
    return selected, windows[~keep, 0], moved


def batches() -> list[tuple[str, slice]]:
    """Preserve the three disjoint sets when batching."""
    result, lo = [], 0
    for part, count in PARTS.items():
        for start in range(0, count, clips.BATCH):
            stop = min(start+clips.BATCH, count)
            result.append((f"{part}-{start//clips.BATCH:03}", slice(lo+start, lo+stop)))
        lo += count
    return result


class ActionSource(Protocol):
    """A random-access HDF5 dataset or array, never coerced to a whole array."""
    shape: tuple[int, ...]

    def __len__(self) -> int: ...

    def __getitem__(self, rows: slice) -> np.ndarray: ...


def extract(actions: ActionSource, start: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Return ten consecutive [B,10] action blocks, never reading command 51."""
    if (start.ndim != 1 or not np.issubdtype(start.dtype, np.integer)
            or actions.shape[1:] != (2,) or (start < 0).any() or (start > len(actions)-51).any()
            or mean.shape != (2,) or std.shape != (2,) or not np.isfinite([mean, std]).all()
            or (std <= 0).any()):
        raise ValueError("Invalid two-segment inputs")
    raw = np.stack([actions[i:i+50] for i in start])
    if not np.isfinite(raw).all():
        raise ValueError("No terminal padding allowed in 50 executed commands")
    return ((raw-mean)/std).astype(np.float32).reshape(len(start), 10, 10)


def metadata(f) -> tuple[dict, np.ndarray, np.ndarray]:
    source = clips.OUT/"clips.json"
    old = read(source)
    windows = np.asarray(old["windows"], dtype=np.int64)
    lengths, offsets = (f[key][:].ravel().astype(np.int64) for key in ("ep_len", "ep_offset"))
    ids, times = (f[key][:].ravel() for key in ("episode_idx", "step_idx"))
    check(old["splits"] == clips.PARTS and old["collector"] == sha256_file(Path(clips.__file__))
          and read(clips.OUT/"raw.json")["design"] == sha256_file(source)
          and [digest(a) for a in (lengths, offsets, ids, times)] == old["metadata_sha256"]
          and len(windows) == len(np.unique(windows[:, 0])) == sum(clips.PARTS.values()),
          "Mismatched original sources")
    kept, excluded, moved = [], {}, {}
    lo = 0
    for name, count in clips.PARTS.items():
        part, dropped, moved[name] = extend(windows[lo:lo+count], lengths)
        check(len(part) == PARTS[name] and moved[name] == MOVED[name], "Unexpected window alignment")
        excluded[name] = dropped.tolist()
        kept.append(part)
        lo += count
    selected = np.concatenate(kept)
    e, t = selected.T
    start = offsets[e]+t
    idx = start[:, None]+np.arange(51)
    check(np.all(ids[idx] == e[:, None]) and np.all(times[idx] == t[:, None]+np.arange(51)),
          "Two segments do not share the same physical episode clock")
    stats = old["normalization"]
    mean, std = (np.array(stats[k], dtype=np.float32) for k in ("mean", "std"))
    commands = extract(f["action"], start, mean, std)
    design = dict(original=sha256_file(source), protocol=sha256_file(PROTOCOL),
                  collector=sha256_file(Path(__file__)), splits=PARTS, windows=selected.tolist(),
                  moved=moved, excluded=excluded, normalization=stats, actions=digest(commands))
    return design, start, commands


def prepare(verify: bool) -> None:
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(clips.SOURCE, "r", rdcc_nbytes=96*2**20) as f:
        design, start, commands = metadata(f)
        clips.save(OUT/"clips.json", design, verify)
        pixels = f["pixels"]
        check(pixels.shape[1:] == (224, 224, 3) and pixels.dtype == np.uint8, "Camera mismatch")
        samples, truth = {}, {}
        for key, group in batches():
            a = start[group]
            x = np.empty((len(a), 11, 224, 224, 3), dtype=np.uint8)
            for j, first in enumerate(a):
                x[j] = pixels[first:first+51][::5]
            data = dict(pixels=x, command=commands[group])
            samples[key] = {k: clips.array(CACHE/k/(key+".npy"), v, verify) for k, v in data.items()}
            if not key.startswith("fit-"):
                s = np.stack([f["state"][i:i+51][::5] for i in a])
                check(s.shape == (len(a), 11, 7) and np.isfinite(s).all(), "Invalid scoring state")
                truth[key] = clips.array(CACHE/"score"/(key+".npy"), s, verify)
            print("Checked 51-frame source", key, len(a), flush=True)
    signature = sha256_file(OUT/"clips.json")
    clips.save(OUT/"raw.json", dict(design=signature, samples=samples), verify)
    clips.save(OUT/"score.json", dict(design=signature, states=truth), verify)
    print("Verified 50 commands", len(start), len(samples), len(truth), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    prepare(parser.parse_args().verify)
