"""Probe visible object motion with one frozen readout of real and predicted LeWM codes."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_video_memory as previous
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_video_last as last
from mqr.jepa import visible_content as vc

video, vm = last.video, last.vm
source, seal, archive = video.source, video.seal, video.archive
VIEW = "image"
TIMES = (5, 15, 25)
LEVELS = (48, 32, 64)
SHORT = ("current", "previous")
LEARNED = (*video.MODES, *SHORT)
BASELINES = ("hold", "observed", "other", "lewm", "shrink", "commands", "velocity", "ridge")
METHODS = (*BASELINES, *LEARNED)


def paths(pilot: int) -> tuple:
    if pilot:
        p = source.CACHE / "content" / f"trial{pilot}"
        return p, p / "arrays"
    return source.OUT / "content", source.CACHE / "content"


def inputs(pilot: int, gpu: str) -> tuple:
    trial = int(bool(pilot))
    spec, cfg, table, views, cross, _ = last.bind(trial, gpu)
    folder, _ = last.paths(trial)
    approved = signed(folder / "audit.json")
    check(read(folder / "design.json") == spec and approved["submitted"] == sha(folder / "submitted.json")
          and signed(folder / "submitted.json")["design"] == sha(folder / "design.json"),
          "Changed one-command support")
    files = (Path(__file__), Path(vc.__file__), Path(previous.__file__),
             ROOT / "analysis/mqr_jepa_video_content_protocol.md", ROOT / "test_mqr_jepa_video_content.py",
             ROOT / "analysis/mqr_jepa_video_content.py")
    design = dict(pilot=pilot, gpu=gpu, view=VIEW, thresholds=list(LEVELS), times=list(TIMES),
                  methods=list(METHODS), seeds=cfg["seeds"], models=sha(folder / "audit.json"),
                  paired=sha(cross / "audit.json"), support=4 if pilot else 80,
                  files={str(p.relative_to(ROOT)): sha(p) for p in files})
    return design, table, views[VIEW]


def code_indices(table: dict, data: dict, config: dict) -> tuple:
    frames, pos, inv, fit = vc.register(table["frames"], table["starts"][:, 0], config["support"])
    codes = data["z"].reshape(-1, 192)[pos]
    check(np.array_equal(codes[inv], data["z"]) and
          (config["pilot"] or len(fit) == 3270 and len(frames) == 5361), "Different video codes")
    return frames, inv, fit, codes


def camera(frames: np.ndarray, pilot: int) -> np.ndarray:
    x = source.real.decode(source.assets.BASE / source.assets.VIEWS[VIEW], frames)
    folder = source.paths(2 if pilot else 0)[0]
    hashes = signed(folder / "submitted.json")["videos"][VIEW]["blocks"]
    n = source.visual.BATCH
    check([digest(x[i:i+n]) for i in range(0, len(x), n)] == hashes, "Different decoded camera")
    return x


def measurements(rgb: np.ndarray, threshold: int) -> dict:
    rows = [vc.labels(rgb[j:j+128], threshold) for j in range(0, len(rgb), 128)]
    return {k: np.concatenate([part[k] for part in rows]) for k in rows[0]}


def short_records(pilot: int, seed: int) -> dict:
    a, b = last.cross.paths(2 if pilot else 0)
    x, y = last.paths(int(bool(pilot)))
    key = str(seed)
    path = a / VIEW / (key + ".json")
    item = signed(path)
    check(signed(a / "submitted.json")["panels"][VIEW]["seeds"][key] == sha(path)
          and item["seed"] == seed and item["view"] == VIEW, "Changed single-frame snapshot")
    newer = signed(x / "submitted.json")["records"][VIEW][key]
    return dict(current=(b / VIEW / key / "current", item["short"]["current"]["receipts"]),
                previous=(y / VIEW / key, newer["short"]["previous"]["receipts"]))


def weights(folder: Path, items: list, j: int, bounds: tuple) -> dict:
    item = items[j]
    check((item["first"], item["stop"]) == bounds, "Misaligned pre-update model")
    return archive.retrieve(folder / str(j) / "before.npz", item["weights"])


@torch.no_grad()
def short_inputs(pilot: int, table: dict, data: dict) -> tuple:
    cut = video.batches(table["starts"][:, 0], pilot)[0][0]
    history, factual, _, scale = last.cross.known(data, table, cut)
    index = history[1][:, -1, 8:10]
    return dict(current=last.cross.pair.latest(factual),
                previous=last.isolate(factual, index, scale)), scale.target


@torch.no_grad()
def predictions(pilot: int, table: dict, data: dict, seed: int) -> dict:
    """Read only factual unquantized predictions and pre-update short-context models."""
    root, cache = video.paths(int(bool(pilot)))
    receipt = signed(root / "submitted.json")
    groups = video.batches(table["starts"][:, 0], pilot)
    panels = {}
    for arm in vm.ARMS:
        row, folder = previous.submitted(root, cache, receipt, VIEW, f"{seed}-{arm}")
        parts = []
        for j, (span, item) in enumerate(zip(groups, row["batches"], strict=True)):
            check((item["first"], item["stop"]) == span, "Different release")
            part = archive.retrieve(folder / str(j) / "predictions.npz", item["outputs"])
            parts.append({k: v[:, ::2] for k, v in part.items() if k in video.MODES})
        panels.update({k: np.concatenate([t[k] for t in parts]) for k in parts[0]})
    contexts, scale = short_inputs(pilot, table, data)
    net = vm.Predictor("ring").eval().requires_grad_(False).cuda()
    for key, (p, records) in short_records(pilot, seed).items():
        pieces = []
        for j, span in enumerate(groups):
            state = weights(p, records, j, span)
            net.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
            x = contexts[key].subset(slice(*span))
            pieces.append((net(x)[:, ::2] * scale).cpu().numpy())
        panels[key] = np.concatenate(pieces)
    shape = (len(table["starts"]) - groups[0][0], 3, 192)
    check(set(panels) == set(LEARNED) and all(v.shape == shape and np.isfinite(v).all()
                                              for v in panels.values()), "Missing visual forecast")
    return panels


def shortcuts(table: dict, history: np.ndarray, targets: np.ndarray, areas: np.ndarray,
              cut: int, device: str) -> dict:
    """Trained only on support targets. No query labels or future image inputs."""
    deltas = {k: [] for k in ("shrink", "commands", "velocity", "ridge")}
    current = history[:, -1]
    recent = current - history[:, -2]
    for i, time in enumerate(TIMES):
        active = (areas[:cut, 0] > 0) & (areas[:cut, i+1] > 0)
        ids = np.flatnonzero(active)
        truth = targets[ids, i+1] - targets[ids, 0]
        mean, a = vc.coefficients(current[ids], truth, targets[ids, i+1])
        deltas["shrink"].append((mean - current[cut:]) * a)
        deltas["velocity"].append(recent[cut:] * (time / 5))
        u = table["actions"][:, 5:5+time//5].astype(float).reshape(len(current), time, 2).sum(1)
        for key, x in (("commands", u), ("ridge", np.column_stack((current, recent, u)))):
            fitted = vc.fit(x[ids], truth, device=device)
            deltas[key].append(fitted(x[cut:]))
    return {k: np.stack(t, 1) for k, t in deltas.items()}


def prepare(table: dict, data: dict, lookup: tuple, labels: dict, cut: int,
            raw: list[dict]) -> dict:
    _, index, support, z = lookup
    decoder = vc.decode(z[support], labels["target"][support], labels["count"][support], device="cuda:0")
    now = data["z"][cut:, 5:6].astype(float)
    history = decoder(data["z"][:, :6])
    aligned = index[:, (5, 6, 8, 10)]
    actual = labels["target"][aligned]
    area = labels["count"][aligned]
    simple = shortcuts(table, history, actual[:cut], area[:cut], cut, "cuda:0")
    paired = vc.mismatched(table["starts"][cut:])
    future = data["z"][cut:, 6::2].astype(float)
    for k, alt in (("observed", future), ("other", future[paired]), ("lewm", data["rollout"][cut:, ::2])):
        simple[k] = (alt - now) @ decoder.weight
    simple["hold"] = np.zeros_like(simple["observed"])
    estimates = {k: np.stack([arm[k].astype(float) @ decoder.weight for arm in raw]) for k in LEARNED}
    estimates.update({k: v[None] for k, v in simple.items()})
    check(set(estimates) == set(METHODS) and all(np.isfinite(t).all() for t in estimates.values()),
          "Nonfinite decoded motion")
    return dict(**estimates, weight=decoder.weight, bias=decoder.bias, origin=history[cut:, -1])


def main() -> None:
    args, gpu = video.options(), source.visual.setup()
    spec, table, data = inputs(args.pilot, gpu)
    root, cache = paths(args.pilot)
    seal(root / "design.json", spec, False)
    mapping = code_indices(table, data, spec)
    cut = video.batches(table["starts"][:, 0], args.pilot)[0][0]
    raw = [predictions(args.pilot, table, data, seed) for seed in spec["seeds"]]
    entries = [archive.retain(cache / f"forecasts{j}.npz", value, args.verify) for j, value in enumerate(raw)]
    print("Checked original and single-observation forecasts", len(raw), flush=True)
    rgb = camera(mapping[0], args.pilot)
    records = {}
    for t in LEVELS:
        labels = measurements(rgb, t)
        values = prepare(table, data, mapping, labels, cut, raw)
        records[str(t)] = dict(labels=archive.retain(cache / f"labels{t}.npz", labels, args.verify),
                               decoded=archive.retain(cache / f"content{t}.npz", values, args.verify))
        print("Submitted visible-object changes", t, flush=True)
    check(spec == inputs(args.pilot, gpu)[0], "Source drift")
    seal(root / "submitted.json", dict(design=sha(root / "design.json"), entries=entries,
                                        thresholds=records), args.verify)


if __name__ == "__main__":
    main()
