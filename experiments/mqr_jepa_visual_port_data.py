"""Build observation-only Reacher histories for learning visual command memory."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_reacher_repeat as previous

native, archive, seal = previous.native, previous.archive, previous.seal
visual = native.base.released.visual
BATCH, SEED = 16, 619503
PARTS = ("fit", "dev")


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        root = native.CACHE / "port_data" / f"trial{pilot}"
        return root, root / "arrays"
    return native.OUT / "port_data", native.CACHE / "port_data"


def sample(old: dict, excluded: np.ndarray, pilot: int) -> dict:
    """Sort the allowlists and sample one [0,150] offset per recording."""
    if (pilot < 0 or excluded.ndim != 1 or excluded.dtype.kind not in "iu"
            or not np.all((0 <= excluded) & (excluded < 10000))):
        raise ValueError("Invalid video exclusions")
    fit, dev, test = [np.asarray(old[k])[:, 0] for k in (*PARTS, "pilot")]
    ids = np.concatenate([fit, dev, test])
    if ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids) or (ids < 0).any() or (ids >= 10000).any():
        raise ValueError("Repeated or invalid source id")
    if pilot:
        chosen = np.setdiff1d(test, excluded)
        if len(chosen) < 8:
            raise ValueError("Not enough pilot videos")
        return {k: np.c_[chosen[j*4:j*4+4], np.zeros(4, int)] for j, k in enumerate(PARTS)}
    rng = np.random.default_rng(SEED)
    groups = {}
    for k, v in zip(PARTS, (fit, dev), strict=True):
        chosen = np.setdiff1d(v, excluded)
        if not len(chosen):
            raise ValueError("Empty video group")
        groups[k] = np.c_[chosen, rng.integers(151, size=len(chosen))]
    return groups


def design(f, pilot: int, gpu: str) -> dict:
    lens = f["ep_len"][:].astype(np.int64)
    check(len(lens) == 10000 and np.all(lens == 201)
          and np.array_equal(f["ep_offset"][:], 201*np.arange(len(lens))), "Different recording layout")
    eligible = previous.prior.approved(lens)[0]
    ep, t = np.divmod(np.arange(lens.sum()), 201)
    internal = native.partition(ep, t, lens)
    repeated = [g["selection"] for trial in (0, 1) for g in previous.allocation(previous.permitted(), trial)]
    excluded = np.r_[np.concatenate(list(internal.values()))[:, 1], np.concatenate(repeated)[:, 1]]
    chosen = sample(eligible, excluded, pilot)
    check([len(x) for x in chosen.values()] == ([4, 4] if pilot else [1527, 1523]),
          "Changed allowlist")
    ref = native.OUT/"public"
    basics = read(ref/"design.json")["common"]
    check(signed(ref/"audit.json")["submitted"] == sha(ref/"submitted.json")
          and native.release() == basics["release"] and native.DATA.stat().st_size == basics["size"],
          "Different published release")
    sources = (Path(__file__), Path(native.__file__), Path(previous.__file__), Path(visual.__file__),
               Path(previous.prior.__file__), Path(archive.__file__),
               ROOT/"analysis/mqr_jepa_visual_port_data_protocol.md",
               ROOT/"analysis/mqr_jepa_visual_port_data.py", ROOT/"test_mqr_jepa_visual_port_data.py")
    return dict(pilot=pilot, gpu=gpu, batch=BATCH, seed=SEED, excluded=digest(excluded),
                source=sha(ref/"design.json"), release=basics["release"]["revision"], scale=basics["scale"],
                layout={k: v.tolist() for k, v in chosen.items()},
                files={str(p.relative_to(ROOT)): sha(p) for p in sources})


def chunks(spec: dict):
    for part in PARTS:
        values = spec["layout"][part]
        for i in range(0, len(values), BATCH):
            yield f"{part}-{i//BATCH:03}", np.asarray(values[i:i+BATCH])


def observations(f, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The only data-bearing fields are RGB and the preceding motor requests."""
    if (rows.ndim != 2 or rows.shape[1] != 2 or not len(rows) or rows.dtype.kind not in "iu"
            or np.any((rows[:, 1] < 0) | (rows[:, 1] > 150)) or (rows[:, 0] < 0).any()
            or np.any(rows[:, 0] >= 10000)):
        raise ValueError("Invalid 51-frame interval")
    starts = 201*rows[:, 0]+rows[:, 1]
    rgb = np.stack([f["pixels"][j:j+51] for j in starts])
    u = np.stack([f["action"][j:j+50] for j in starts])
    check(u.shape == (len(rows), 50, 2) and u.dtype == np.float64 and np.isfinite(u).all()
          and np.max(abs(u)) <= 1. and rgb.shape == (len(rows), 51, 224, 224, 3)
          and rgb.dtype == np.uint8, "Broken request or image")
    return rgb, u


def windows(u: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Return [B,6,5,10] for starts 0,5,...,25. No overlap across recordings."""
    if (u.shape != (len(u), 50, 2) or not len(u) or not np.isfinite(u).all()
            or scale.shape != (2, 2) or not np.isfinite(scale).all() or (scale[1] <= 0).any()):
        raise ValueError("Need 50 finite motor requests and published action scales")
    x = ((u.astype(float)-scale[0])/scale[1]).astype(np.float32).reshape(len(u), 10, 10)
    return np.stack([x[:, i:i+5] for i in range(6)], 1)


def forecast(net, z: torch.Tensor, commands: torch.Tensor) -> torch.Tensor:
    """Predict each five-block path from its initial code, never the next observed code."""
    n = len(z)
    if z.shape != (n, 6, 192) or commands.shape != (n, 6, 5, 10):
        raise ValueError("Invalid image or action windows")
    history = [z.reshape(-1, 192)]
    encoded = net.action_encoder(commands.reshape(-1, 5, 10))
    for j in range(5):
        x = torch.stack(history[-3:], 1)
        history.append(net.predict(x, encoded[:, max(0, j-2):j+1])[:, -1])
    return torch.stack(history[1:], 1).reshape(n, 6, 5, 192)


def extract(net, rgb: np.ndarray, u: np.ndarray, scale: np.ndarray) -> dict:
    pixels = rgb.reshape(-1, 224, 224, 3)
    pieces = [visual.encode(net, pixels[i:i+128]) for i in range(0, len(pixels), 128)]
    z = np.concatenate(pieces).reshape(len(rgb), 51, 192)
    x = torch.as_tensor(z[:, :26:5].copy(), device="cuda:0")
    commands = torch.as_tensor(windows(u, scale), device=x.device)
    pred = forecast(net, x, commands).cpu().numpy()
    check(np.isfinite(pred).all(), "Nonfinite frozen forecast")
    return dict(commands=u, codes=z, predictions=pred)


@torch.inference_mode()
def main() -> None:
    from stable_worldmodel.wm.utils import load_pretrained
    args, gpu = previous.options(), visual.setup()
    root, cache = paths(args.pilot)
    with h5py.File(native.DATA, "r", swmr=True, rdcc_nbytes=32 << 20) as f:
        spec = design(f, args.pilot, gpu)
        seal(root/"design.json", spec, False)
        fingerprint = sha(root/"design.json")
        net = load_pretrained(str(native.WEIGHTS/"weights.pt")).eval().requires_grad_(False).cuda()
        frozen = archive.hashes(net)
        receipts = {}
        for name, rows in chunks(spec):
            file = root/"receipts"/(name+".json")
            ready = file.with_suffix(".verified.json") if args.verify else file
            if not (args.resume and ready.exists()):
                rgb, u = observations(f, rows)
                data = extract(net, rgb, u, np.array(spec["scale"]))
                arrays = archive.retain(cache/(name+".npz"), data, args.verify)
                seal(file, dict(design=fingerprint, name=name, rgb=digest(rgb), arrays=arrays), args.verify)
                del data, rgb, u
            receipt = signed(file) if args.verify else read(file)
            check(receipt["design"] == fingerprint and receipt["name"] == name, "Stale clip")
            receipts[name] = sha(file)
            if args.pilot or not len(receipts) % 16:
                print("Recorded visual histories", name, flush=True)
        check(frozen == archive.hashes(net) and spec == design(f, args.pilot, gpu), "Release changed")
        seal(root/"submitted.json", dict(design=fingerprint, model=frozen, clips=receipts), args.verify)


if __name__ == "__main__":
    main()
