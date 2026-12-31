"""Prequential UR5 queries. Only completed video batches may update the camera relation."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_camera_scale as source
from mqr.jepa import paired_motion as pm

OUT, CACHE = source.clips.OUT / "paired_motion", source.clips.CACHE / "paired_motion"
store, sim, sha = source.store, source.sim, source.sha
VIEWS = source.clips.VIEWS
SEED = 290735


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify", action="store_true")
    return parser.parse_args()


def layout(pilot: bool) -> tuple:
    """The short trial selects only support episodes after the visual archive integrity check."""
    return (CACHE / "pilot2", CACHE / "pilot2" / "cache", 72, 80, TRAIN[:1]) if pilot else (
        OUT, CACHE / "full", 80, 136, TRAIN)


def design(pilot: bool, gpu: str) -> dict:
    _, _, start, stop, weights = layout(pilot)
    files = (Path(__file__), Path(source.__file__), Path(pm.__file__), Path(store.__file__),
             Path(source.frozen.__file__), Path(source.clips.__file__),
             ROOT / "mqr/jepa/orthogonal_innovation.py", ROOT / "mqr/jepa/temporal_trust.py",
             ROOT / "analysis/mqr_jepa_paired_motion.py", ROOT / "analysis/mqr_jepa_paired_motion_protocol.md",
             ROOT / "analysis/mqr_jepa_camera_scale.py", ROOT / "analysis/mqr_jepa_recorded_content.py",
             ROOT / "analysis/mqr_jepa_protected_recording.py",
             ROOT / "test_mqr_jepa_paired_motion.py", source.OUT / "scores.json",
             source.clips.OUT / "submitted.json", source.frozen.origins.OUTPUT)
    path = source.OUT / "scores.json"
    check(read(path.with_suffix(".verified.json")) == dict(record=sha(path)), "Missing reference receipt")
    return dict(code={str(p.relative_to(ROOT)): sha(p) for p in files}, gpu=gpu, views=list(VIEWS),
                methods=list(pm.METHODS), weights=list(weights), start=start, stop=stop, batch=4,
                steps=[5, 15, 25], penalty=pm.PENALTY, seed=SEED, torch=str(torch.__version__))


def cameras(stop: int) -> dict:
    """Use the existing whitelist loader and keep no labels or simulator masks."""
    receipt = source.recording()
    data = {}
    for view in VIEWS:
        raw = source.camera(receipt, view)
        mask = raw["starts"][:, 0] < stop
        data[view] = {k: x[mask] for k, x in raw.items() if k != "reference"}
    a, b = (data[v] for v in VIEWS)
    check(all(np.array_equal(a[k], b[k]) for k in ("starts", "frames"))
          and np.all(np.diff(a["frames"], axis=1) == 5)
          and np.array_equal(np.unique(a["starts"][:, 0]), np.arange(stop)), "Unpaired recordings")
    return data


def shuffle(ids: np.ndarray) -> np.ndarray:
    """First nonzero cyclic shift with no within-episode targets."""
    for offset in range(1, len(ids)):
        result = np.roll(np.arange(len(ids)), offset)
        if np.all(ids != ids[result]):
            return result
    raise ValueError("No complete cross-episode shift")


def observe(camera: dict, seed: int, ids: np.ndarray, device: str) -> pm.Query:
    """No intermediate future frames enter the decision interface."""
    def take(column, frames):
        return torch.as_tensor(camera[column][ids[:, None], frames], device=device)
    return pm.Query.observe(take("raw", [5, 10]), take(str(seed), list(range(6))), take(str(seed), [10])[:, 0])


def completed(camera: dict, seed: int, ids: np.ndarray, device: str) -> torch.Tensor:
    return torch.as_tensor(camera[str(seed)][ids[:, None], [5, 6, 8, 10]], device=device)


@dataclass(frozen=True)
class Stream:
    scale: torch.Tensor
    self_scale: torch.Tensor
    peer_scale: torch.Tensor
    stats: dict[str, pm.Statistics]
    frozen: pm.Predictor

    def report(self) -> dict:
        return dict(count=self.stats["ring"].count, scale=self.scale.tolist(),
                    self_scale=self.self_scale.tolist(), peer_scale=self.peer_scale.tolist(),
                    state={k: v.nbytes() for k, v in self.stats.items()})


@torch.no_grad()
def update(source_frames: pm.Query, source_tail: torch.Tensor, peer_tail: torch.Tensor,
           episodes: np.ndarray, past: Stream | None) -> Stream:
    """Accumulate only the just-completed group. Inactive streams stay in host memory."""
    dev = source_frames.raw.device
    check(dev == torch.device("cuda:0") and len(episodes) == len(source_frames.raw),
          "Updates run on physical GPU 0")
    if past is None:
        s, a, b = source_frames.scales(), pm.target_scale(source_tail), pm.target_scale(peer_tail)
    else:
        s, a, b = (v.to(dev) for v in (past.scale, past.self_scale, past.peer_scale))
    xx = source_frames.coordinates(s)
    teacher = pm.target(peer_tail, b)
    alternate = {"self": pm.target(source_tail, a), "shuffled": teacher[shuffle(episodes)]}
    stats = {}
    for kind in pm.LEARNED:
        old = past.stats[kind] if past else None
        moment = pm.Statistics.include(xx[kind], alternate.get(kind, teacher), old)
        if past is None and kind == "ring":
            fixed = moment.solve().to("cpu")
        stats[kind] = moment.to("cpu")
    return Stream(s.cpu(), a.cpu(), b.cpu(), stats, fixed if past is None else past.frozen)


def nearest(vectors: np.ndarray, cut: int) -> np.ndarray:
    """Fit-free retrieval, with equal distances resolved in original library order."""
    check(vectors.ndim == 2 and np.isfinite(vectors).all() and 5 <= cut < len(vectors), "Bad vectors")
    distance = cdist(vectors[cut:], vectors[:cut], metric="sqeuclidean")
    return np.argsort(distance, axis=1, kind="stable")[:, :5]


@torch.no_grad()
def submit(query: pm.Query, cut: int, model: Stream) -> dict:
    """Library and query pass through one pre-update readout. No peer argument exists."""
    device = query.raw.device
    check(device == torch.device("cuda:0"), "Fit pre-update readouts on physical GPU 0")
    x = query.coordinates(model.scale.to(device))
    indices = {k: nearest(x[k].cpu().numpy(), cut) for k in ("raw", "z", "pair", "untrained")}
    results = {}
    ring = model.stats["ring"].to(device).solve()
    for name in pm.PREDICTIONS:
        if name in ("ring", "swap"):
            head = ring
        elif name == "frozen":
            head = model.frozen.to(device)
        else:
            head = model.stats[name].to(device).solve()
        p = head(x[name])
        results[name] = p[cut:].cpu().numpy()
        indices[name] = nearest(pm.augment(x["pair"], p).cpu().numpy(), cut)
        if name == "ring":
            indices["predicted"] = nearest(p.cpu().numpy(), cut)
    return dict(indices=np.stack([indices[k] for k in pm.METHODS]),
                predicted=np.stack([results[k] for k in pm.PREDICTIONS]))

def stream_keys(weights: tuple) -> list:
    fixed, wrist = VIEWS
    return [(a, b, w, f"{a}-s{w}") for a, b in ((fixed, wrist), (wrist, fixed)) for w in weights]


def query_indices(episodes: np.ndarray, first: int, batch: int) -> np.ndarray:
    check(first <= batch and np.array_equal(np.unique(episodes[episodes < first]), np.arange(first)),
          "Missing library episodes")
    return np.flatnonzero((episodes < first) | ((episodes >= batch) & (episodes < batch+4)))


def prequential(episodes: np.ndarray, start: int, stop: int, keys: list, learn, choose) -> tuple:
    """Commit all camera streams before the same batch may become a training target."""
    check(stop > start and (stop-start) % 4 == 0 and np.array_equal(np.unique(episodes), np.arange(stop))
          and np.all(np.diff(episodes) >= 0), "Invalid batch time order")
    library = np.flatnonzero(episodes < start)
    models = {tag: learn(a, b, w, library, None) for a, b, w, tag in keys}
    log = {}
    for e in range(start, stop, 4):
        ids = query_indices(episodes, start, e)
        current = ids[len(library):]
        batch = log[str(e)] = {}
        for a, _, w, tag in keys:
            batch[tag] = choose(a, w, tag, e, ids, len(library), models[tag])
        for a, b, w, tag in keys:
            models[tag] = learn(a, b, w, current, models[tag])
        print("Submitted paired-view indices", e, len(current), flush=True)
    return log, models


@torch.no_grad()
def run(args: argparse.Namespace) -> None:
    gpu, device = store.bind(), "cuda:0"
    cfg = design(args.pilot, gpu)
    out, cache, start, stop, weights = layout(args.pilot)
    sim.save(out / "design.json", cfg, args.verify)
    data = cameras(stop)
    ep = data[VIEWS[0]]["starts"][:, 0]
    def learn(a, b, w, ids, old):
        return update(observe(data[a], w, ids, device), completed(data[a], w, ids, device),
                      completed(data[b], w, ids, device), ep[ids], old)
    def choose(a, w, tag, e, ids, cut, old):
        check(old.stats["ring"].count == int(np.sum(ep < e)), "Invalid prequential prefix")
        receipt = old.report()
        arrays = submit(observe(data[a], w, ids, device), cut, old)
        arrays.update(query=ids[cut:], library=ids[:cut])
        receipt["arrays"] = store.retain(cache / tag / f"{e}.npz", arrays, args.verify)
        return receipt
    log, models = prequential(ep, start, stop, stream_keys(weights), learn, choose)
    check(cfg == design(args.pilot, gpu), "Changed cross-view code")
    last = {k: v.report() for k, v in models.items()}
    sim.write(out / "submitted.json", dict(design=sha(out / "design.json"), batches=log, final=last,
                                          frames=digest(data[VIEWS[0]]["frames"])), args.verify)
    print("Verified paired cameras", len(models), len(log), flush=True)


if __name__ == "__main__":
    run(options())
