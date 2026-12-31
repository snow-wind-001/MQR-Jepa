"""Generate spatial and causal action features from scene-separated PushT clips."""
from __future__ import annotations

from copy import deepcopy
from importlib import import_module
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_push_families as manifest
from experiments import mqr_jepa_video_memory as video
from mqr.jepa import motion_regions as regions, region_masks as masks

base = manifest.base
archive, seal, lewm = base.archive, base.seal, base.released
PARTS = ("fit", "calibration", "diagnostic")
PATCHES = ("early", "middle", "late", "random")
SEED, RANDOM, BATCH = 538029, 192041, 12


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        root = base.CACHE / "scene" / f"trial{pilot}"
        return root, root / "arrays"
    return base.OUT / "scene", base.CACHE / "scene"


def select(groups: dict, length: np.ndarray, pilot: int) -> tuple[dict, np.ndarray]:
    """Use the same 46-frame rule for every video, including all short examples."""
    episodes = groups["allocated"]
    key = {j: family for j, family, n in groups["inventory"]}
    if len(key) != len(groups["inventory"]) or pilot < 0:
        raise ValueError("Invalid inventory or pilot")
    forbidden = set(groups["roles"]["excluded"])
    for k in PARTS:
        chosen = set(groups["roles"][k])
        if not chosen or chosen.intersection(forbidden) or len(chosen) != len(groups["roles"][k]):
            raise ValueError("Initial scenes must be disjoint across all roles")
        forbidden.update(chosen)
    calibration, seen = [], set()
    for j in episodes["fit"]:
        if key[j] not in seen:
            calibration.append(j)
            seen.add(key[j])
    rng = np.random.default_rng(SEED)
    layout = {}
    for k in PARTS:
        ids = np.array(episodes[k], dtype=np.int64)
        if (not np.array_equal(ids, np.unique(ids)) or (ids < 0).any() or (ids >= len(length)).any()
                or (length[ids] < 46).any()):
            raise ValueError("Duplicate or short trajectory")
        t = rng.integers(0, length[ids]-45)
        layout[k] = np.c_[ids, t]
    all_ids = np.concatenate([a[:, 0] for a in layout.values()])
    check(len(np.unique(all_ids)) == len(all_ids), "Shared clip")
    for k in PARTS:
        check({key[int(e)] for e in layout[k][:, 0]} == set(groups["roles"][k]), "Role mismatch")
    if pilot:
        rows = layout["fit"]
        if len(rows) < 19:
            raise ValueError("Wiring requires nineteen training sources")
        layout = dict(fit=rows[:15], calibration=rows[15:17], diagnostic=rows[17:19])
        calibrate = rows[:15]
    else:
        x = {e: t for e, t in layout["fit"]}
        calibrate = np.array([[j, x[j]] for j in calibration[:64]], dtype=np.int64)
    return layout, calibrate


def design(f, pilot: int, gpu: str) -> dict:
    book = signed(manifest.OUT/"submitted.json")
    audit = signed(manifest.OUT/"audit.json")
    check(book["design"] == manifest.design() and audit["submitted"] == sha(manifest.OUT/"submitted.json"),
          "Unverified layout separation")
    lens, offset = f["ep_len"][:].astype(np.int64), f["ep_offset"][:]
    layout, cal = select(book, lens, pilot)
    old = read(base.OUT/"dev/design.json")["common"]
    check(all(sha(Path(import_module(k).__file__)) == v for k, v in old["libs"].items()),
          "Runtime differs from the released control comparison")
    check(digest(lens) == old["archive"]["lengths"] and np.array_equal(offset, np.r_[0, lens.cumsum()[:-1]])
          and old["release"] == lewm.release() and old["libs"] == read(base.OUT/"public/design.json")["common"]["libs"],
          "Different published release")
    files = (Path(__file__), Path(regions.__file__), Path(masks.__file__), Path(lewm.__file__),
             ROOT/"analysis/mqr_jepa_region.py", ROOT/"analysis/mqr_jepa_region_union.py",
             Path(manifest.__file__), Path(archive.__file__), Path(video.__file__),
             Path(lewm.visual.__file__), ROOT/"analysis/mqr_jepa_push_scene_data.py",
             ROOT/"analysis/mqr_jepa_push_scene_data_protocol.md", ROOT/"test_mqr_jepa_push_scene_data.py")
    return dict(pilot=pilot, gpu=gpu, layout={k: v.tolist() for k, v in layout.items()}, controls=cal.tolist(),
                sources=sha(manifest.OUT/"audit.json"), calibration=sha(base.OUT/"dev/design.json"),
                scale=old["scales"], patch_seed=RANDOM, seed=SEED, batch=BATCH, release=lewm.CHECKPOINT,
                code={str(k.relative_to(ROOT)): sha(k) for k in files})


def chunks(cfg: dict):
    for role in PARTS:
        v = cfg["layout"][role]
        for i in range(0, len(v), BATCH):
            yield role, f"{role}-{i//BATCH:03d}", np.array(v[i:i+BATCH])


def raw(f, rows: np.ndarray) -> tuple:
    """Read only the selected ten frames and 45 past or candidate action rows."""
    index = f["ep_offset"][:][rows[:, 0]] + rows[:, 1]
    x, u = [], []
    for (e, t), j in zip(rows, index, strict=True):
        check(f["episode_idx"][j] == f["episode_idx"][j+45] == e and
              f["step_idx"][j] == t and f["step_idx"][j+45] == t+45, "Incorrect clip boundaries")
        x.append(f["pixels"][j:j+46:5])
        u.append(f["action"][j:j+45])
    return np.stack(x), np.stack(u)


def colors(f, cfg: dict) -> np.ndarray:
    images, actions = raw(f, np.array(cfg["controls"]))
    selected = images[:, (0, 4, 9)]
    motion = np.stack([v.astype(float).sum(1) for v in np.split(actions, [20], axis=1)], axis=1)
    palette = regions.centers(selected)
    readings = regions.Segmenter(palette).sequence(selected)
    return regions.assign(palette, readings, motion).palette


def teacher(palette: regions.Segmenter, rgb: np.ndarray) -> dict:
    masks_out, desc = [], []
    for sequence in rgb:
        for j, frame in enumerate(sequence):
            layers = masks.teacher(palette, frame, "union")
            desc.append([masks.moment(m) for m in layers])
            if j in (0, 5):
                masks_out.append(np.packbits(layers, axis=-1))
    return dict(measured=np.array(desc).reshape(-1, 10, 2, 9),
                binary=np.stack(masks_out).reshape(-1, 2, 2, 224, 28))


def standard(u: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Match sklearn's float32 transform, including its intermediate rounding."""
    if (u.ndim != 3 or u.shape[1:] != (45, 2) or u.dtype != np.float32 or not len(u)
            or scale.shape != (2, 2) or not np.isfinite(scale).all() or not np.isfinite(u).all()
            or (scale[1] <= 0).any()):
        raise ValueError("Expected 45 finite physical command pairs per clip")
    x = u.copy()
    x -= scale[0]
    x /= scale[1]
    return np.stack([x[:, j:j+25] for j in range(0, 25, 5)], 1).reshape(len(x), 5, 5, 10)


def models() -> tuple:
    original = lewm.model()
    torch.manual_seed(RANDOM)
    random = type(original.encoder)(deepcopy(original.encoder.config)).eval().requires_grad_(False).cuda()
    return original, random


def frames(rgb: np.ndarray) -> tuple:
    """One padded visual call per chunk. Save no future spatial codes inside a rollout."""
    if (rgb.ndim != 5 or rgb.shape[1:] != (10, 224, 224, 3) or rgb.dtype != np.uint8
            or not 0 < len(rgb) <= BATCH):
        raise ValueError("Ten frames per clip and at most twelve clips required")
    batch = np.zeros((128, 224, 224, 3), np.uint8)
    batch[:10*len(rgb)] = rgb.reshape(-1, 224, 224, 3)
    images = lewm.visual.pixels(batch)
    chosen = torch.arange(0, 10*len(rgb), 5, device=images.device)
    return images, chosen


def frozen(model, random, rgb: np.ndarray, control: np.ndarray) -> dict:
    """Public single-image rollout. The hidden activations are used only by separate readouts."""
    n = len(rgb)
    if control.shape != (n, 5, 5, 10) or control.dtype != np.float32 or not np.isfinite(control).all():
        raise ValueError("Expected five standardized plans per clip")
    batch, chosen = frames(rgb)
    outputs = model.encoder(batch, interpolate_pos_encoding=True, output_hidden_states=True)
    last = outputs.last_hidden_state
    z = model.projector(last[:, 0])[:10*n].view(n, 10, 192)
    states = [outputs.hidden_states[0][chosen], outputs.hidden_states[6][chosen], last[chosen],
              random(batch[chosen], interpolate_pos_encoding=True).last_hidden_state]
    store = {name: value[:, 1:].reshape(n, 2, 256, 192).half().cpu().numpy()
             for name, value in zip(PATCHES, states, strict=True)}
    u = torch.as_tensor(control.reshape(n*5, 5, 10), device=z.device)
    past = [z[:, :5].reshape(n*5, 192)]
    encoded = model.action_encoder(u)
    for i in range(5):
        visible = torch.stack(past[-3:], 1)
        act = encoded[:, max(0, i-2):i+1]
        past.append(model.predict(visible, act)[:, -1])
    prediction = torch.stack(past[1:], 1).view(n, 5, 5, 192)
    return dict(z=z.cpu().numpy(), prediction=prediction.cpu().numpy(), **store)


@torch.inference_mode()
def main() -> None:
    import cv2
    cv2.setNumThreads(1)
    args, gpu = video.options(), lewm.visual.setup()
    root, cache = paths(args.pilot)
    with h5py.File(base.DATA, "r", swmr=True) as f:
        cfg = design(f, args.pilot, gpu)
        seal(root/"design.json", cfg, False)
        palette = colors(f, cfg)
        sensor = regions.Segmenter(palette)
        net, random = models()
        signatures = [archive.hashes(t) for t in (net, random)]
        table = {}
        for role, key, group in chunks(cfg):
            file = root / "receipts" / (key+".json")
            ready = file.with_suffix(".verified.json") if args.verify else file
            if not (args.resume and ready.exists()):
                rgb, u = raw(f, group)
                control = standard(u, np.asarray(cfg["scale"]))
                arrays = dict(physical=u, actions=control, **teacher(sensor, rgb), **frozen(net, random, rgb, control))
                check(all(np.isfinite(t).all() for t in arrays.values()), "Nonfinite readout")
                seal(file, dict(key=key, design=sha(root/"design.json"), rgb=digest(rgb),
                                arrays=archive.retain(cache/(key+".npz"), arrays, args.verify)), args.verify)
            item = signed(file) if args.verify else read(file)
            check(item["design"] == sha(root/"design.json") and item["key"] == key, "Stale archive shard")
            table[key] = sha(file)
            if len(table) % 20 == 0 or args.pilot:
                print("Submitted scene clips", key, flush=True)
        check(signatures == [archive.hashes(t) for t in (net, random)] and cfg == design(f, args.pilot, gpu),
              "Changed weights or data")
        seal(root/"submitted.json", dict(design=sha(root/"design.json"), models=signatures,
                                         colors=palette.tolist(), chunks=table), args.verify)


if __name__ == "__main__":
    main()
