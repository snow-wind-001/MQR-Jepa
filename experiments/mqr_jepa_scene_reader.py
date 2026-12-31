"""Fit a foreground-aware spatial head without modifying the frozen scene encoder."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_scene_content as old
from mqr.jepa import scene_reader as sr

archive, seal, data = old.archive, old.seal, old.data


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        trial = data.base.CACHE/"scene_reader"/f"trial{pilot}"
        return trial, trial/"arrays"
    return data.base.OUT/"scene_reader", data.base.CACHE/"scene_reader"


def source(pilot: int, gpu: str) -> tuple:
    book = old.Clips(pilot)
    root, cache = old.paths(int(bool(pilot)))
    status, record = signed(root/"audit.json"), signed(root/"submitted.json")
    check(status["submitted"] == sha(root/"submitted.json") and record["design"] == sha(root/"design.json")
          and read(root/"design.json") == old.design(int(bool(pilot)), gpu, book), "Changed spatial baseline")
    names = [Path(__file__), Path(sr.__file__), Path(old.__file__), Path(archive.__file__),
             ROOT/"analysis/mqr_jepa_scene_reader_protocol.md", ROOT/"analysis/mqr_jepa_scene_reader.py",
             ROOT/"test_mqr_jepa_scene_reader.py"]
    cfg = dict(pilot=pilot, gpu=gpu, parent=sha(root/"audit.json"), source=book.identity,
               steps=4 if pilot else 2048, variants=list(sr.ARMS), training=871922, sampling=182995,
               files={str(p.relative_to(ROOT)): sha(p) for p in names})
    heads = archive.retrieve(cache/"heads.npz", record["arrays"]["heads"])
    return cfg, book, old.head(heads, "late")


def folds(groups: np.ndarray, pilot: bool) -> np.ndarray:
    """Assign both images of a clip, and all clips of its scene, to the same fold."""
    if not len(groups) or groups.ndim != 1 or (not pilot and len(np.unique(groups)) < 3):
        raise ValueError("Expected distinct training scenes")
    return np.repeat(np.unique(groups, return_inverse=True)[1] % 3, 512)


def calibrate(x: np.ndarray, y: np.ndarray, groups: np.ndarray, pilot: bool, full: sr.sc.Map) -> dict:
    split = folds(groups, pilot)
    counts = np.zeros((2, 2, 87), dtype=np.int64)
    models = {}
    for j in np.unique(split):
        held = split == j
        m = full if pilot else old.patch.fit(x[~held], y[~held], device="cuda:0")
        models[f"w{j}"], models[f"b{j}"] = m
        indexes = np.flatnonzero(held)
        for start in range(0, len(indexes), 16384):
            r = indexes[start:start+16384]
            counts += sr.bins(m(x[r]), y[r])
    cut, rates = sr.calibration(counts)
    check(counts.sum() == y.size, "Incomplete fit-only calibration")
    return dict(cut=cut, counts=counts, rates=rates, **models)


def train(x: np.ndarray, y: np.ndarray, rows: np.ndarray, seed: int) -> tuple:
    """Supervise only image occupancy. Keep training moments out of evaluation."""
    torch.manual_seed(seed)
    z = torch.as_tensor(x, dtype=torch.float, device="cuda:0")
    targets = torch.as_tensor(y, dtype=torch.float, device=z.device)
    std, mean = torch.std_mean(z, dim=0, unbiased=False)
    head = sr.PatchReader(mean, std.clamp_min(1.e-6)).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.001, fused=True)
    trace = torch.empty((len(rows), 2), device=z.device)
    for i, ix in enumerate(torch.as_tensor(rows, device=z.device)):
        opt.zero_grad(set_to_none=True)
        logits = head(torch.index_select(z, 0, ix))
        loss = F.binary_cross_entropy_with_logits(logits, torch.index_select(targets, 0, ix))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
        opt.step()
        trace[i] = torch.stack((loss.detach(), norm))
    check(torch.isfinite(trace).all().item() and
          all(w["step"].item() == len(rows) for w in opt.state.values()), "Incomplete optimization")
    return archive.state(head), trace.cpu().numpy()


def predict(maps: dict, data: dict) -> dict:
    """Read the current grid alone, in double precision on the host."""
    submitted = {}
    for key, head in maps.items():
        x = data["random" if key == "random" else "late"].reshape(-1, 256, 192)
        poses = [sr.sc.region_pose(head(x[t:t+32])) for t in range(0, len(x), 32)]
        for field in ("values", "valid"):
            submitted[key+"_"+field] = np.concatenate([getattr(p, field) for p in poses])
    return submitted


def main() -> None:
    import cv2
    cv2.setNumThreads(1)
    args, gpu = data.video.options(), data.lewm.visual.setup()
    cfg, book, linear = source(args.pilot, gpu)
    root, cache = paths(args.pilot)
    seal(root/"design.json", cfg, False)
    fit = book.clips("fit", ("binary", "late", "random"))
    y = sr.sc.local_targets(fit.pop("binary").reshape(-1, 2, 224, 28)).reshape(-1, 98)
    cal = calibrate(fit["late"].reshape(-1, 192), y, book.families("fit"), bool(args.pilot), linear)
    records = {"cal": archive.retain(cache/"cal.npz", cal, args.verify)}
    heads = dict(fixed=linear, threshold=sr.shift(linear, cal["cut"]))
    schedules = {}
    for name in sr.ARMS:
        order = sr.sample(y, cfg["steps"], name != "uniform", cfg["sampling"])
        frames = fit["random" if name == "random" else "late"]
        state, trace = train(frames.reshape(-1, 192), y, order, cfg["training"])
        schedules[name] = digest(order)
        heads[name] = sr.VisibleHead.load(state)
        records[name] = archive.retain(cache/(name+".npz"), dict(**state, trace=trace), args.verify)
        print("Fitted scene reader", name, flush=True)
    del fit, y
    for part in data.PARTS[1:]:
        out = predict(heads, book.clips(part, ("late", "random")))
        records[part] = archive.retain(cache/(part+".npz"), out, args.verify)
        print("Submitted scene reader", part, flush=True)
    check(cfg == source(args.pilot, gpu)[0], "Changed dependencies")
    seal(root/"submitted.json", dict(design=sha(root/"design.json"), arrays=records,
                                     schedules=schedules), args.verify)


if __name__ == "__main__":
    main()
