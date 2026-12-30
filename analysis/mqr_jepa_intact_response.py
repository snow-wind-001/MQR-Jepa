"""Score online multi-step visual prediction on committed E1 development commands.

The order is predict, observe, update. Different horizon learners share no
updates. The learning algorithm cannot access simulator labels or targets of
other horizons. Report the complete denominator and survivor selection. Use
the released visual encoder, not a new learned embedding, for all targets.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_intact_conditioning import initial_blocks
from analysis.mqr_jepa_intact_features import spectrum, unpack
from analysis.mqr_jepa_intact_stream_audit import array, verify_stream
from experiments.mqr_jepa_intact_eval import bind_gpu, sha256_file, write_json
from mqr.jepa.intact_response import OnlineResponse, ResponseConfig, WRITERS

HORIZONS = (1, 3, 5)


def reference_directions(path: np.ndarray, blocks: np.ndarray, name: str) -> np.ndarray:
    """Independent NumPy rotations using a pair of coordinate columns for each write."""
    B, H, D = path.shape
    W = np.broadcast_to(np.eye(D+2, 2, k=-D), (B, D+2, 2)).copy()
    actions = blocks.mean(2)
    keys = np.diff(path, axis=1)
    def length(u):
        return np.sqrt(np.einsum("ij,ij->i", u, u))[:, None]
    def normalize(u):
        return u/np.maximum(length(u), 1e-7)
    ix = list(range(H-1))
    if name == "swap" and H > 2:
        ix[2], ix[1] = ix[1], ix[2]
    for index in ix:
        key, command = keys[:, index], actions[:, index]
        keep = (length(key) > 1e-6) & (length(command) > 1e-6)
        c = normalize(command)
        k = np.column_stack((normalize(key), np.zeros((B, 2))))
        if name in ("ring", "swap"):
            u = normalize((W @ c[:, :, None])[:, :, 0])
            inner = (k*u).sum(1, keepdims=True)
            v = k-inner*u
            keep &= length(v) > 1e-6
            theta = .5*np.arctan2(length(v), inner)
            planes = np.stack((u, normalize(v)), -1)
            a, b = np.cos(theta), np.sin(theta)
            rotate = np.column_stack((a, -b, b, a)).reshape(-1, 2, 2)
            update = W + planes @ ((rotate - np.eye(2)) @ (planes.transpose(0, 2, 1) @ W))
        else:
            update = W*{"sum": 1., "ema": .5, "last": 0.}[name] + k[:, :, None]*c[:, None, :]
        W = np.where(keep[..., None], update, W)
    q = W[:, :D]
    j = np.array([[0., -1.], [1., 0.]])
    x = (path[:, -1]-path[:, 0])
    den = np.square(q).sum((1, 2))[:, None]
    f = (q @ j @ (q.transpose(0, 2, 1) @ x[..., None]))[..., 0]
    f = 2*f/np.maximum(den, 1e-10)
    return np.where((den > 1e-10) & (length(f) > 1e-7*length(x)), f, 0.)


def reference_fit(history: list[tuple], cfg: ResponseConfig) -> dict[str, float]:
    """Refit from all previous available batches; no use of incremental statistics."""
    names = ("longitudinal", *WRITERS)
    if not history:
        return {k:0. for k in names}
    weights = cfg.retention**np.arange(len(history)-1, -1, -1)
    energy = sum(w*np.square(old["longitudinal"]).sum() for w, (old, _) in zip(weights, history))
    out = {}
    for name in names:
        a = sum(w*np.sum(axis[name]*err) for w, (axis, err) in zip(weights, history))
        b = sum(w*np.square(axis[name]).sum() for w, (axis, _) in zip(weights, history))
        bound = .5 if name == "longitudinal" else 1.
        out[name] = float(np.clip(a/max(1e-12, b+cfg.ridge*energy), -bound, bound))
    return out


def retrieval(predicted: np.ndarray, target: np.ndarray) -> dict:
    """Strict top-1 among all real images at one horizon and one fixed weight."""
    check(len(target) > 1 and target.shape == predicted.shape, "Incompatible content references")
    scores = np.square(predicted).sum(1)[:, None] + np.square(target).sum(1) - 2*predicted@target.T
    pos = scores.diagonal().copy()
    np.fill_diagonal(scores, np.inf)
    return {"top1": int(np.sum(pos < scores.min(1))), "n": len(predicted), "spectrum": spectrum(predicted)}


def summary(records: list[dict]) -> dict:
    n = sum(len(b["live"]) for b in records)
    def avg(key: str) -> dict:
        if not n:
            return {}
        names = sorted(records[0][key])
        return {name: sum(sum(b[key][name]) for b in records)/n for name in names}
    return {"n_started":sum(r["size"] for r in records), "n_observed":n,
            "n_ended_at_target":sum(r["endings"] for r in records),
            "mse":avg("squared_errors"), "motion_mse":avg("movement")}


def score_horizon(raw: dict, replay: dict, horizon: int, device: str) -> dict:
    """Check every causal prediction against an independent full-history refit."""
    check(horizon in HORIZONS, "Unregistered horizon")
    learner = OnlineResponse()
    history, records, observations = [], [], []
    predictions = defaultdict(list)
    prev_phase = None
    recent_ids = set()
    for item, outcome in zip(raw["rows"], replay["rows"], strict=True):
        trace = item["rollout"]["trace"]
        count = len(item["starts"])
        check(item["batch"] == outcome["batch"] == learner.completed and item["starts"] == outcome["starts"],
              "Misordered trajectory data")
        episodes = {s[0] for s in item["starts"]}
        check(len(episodes) == count and not episodes.intersection(recent_ids), "Repeated physical episode")
        recent_ids.update(episodes)
        forecasts = unpack(trace["identity_latents"][0], count)
        z0 = forecasts[:, 0]
        p = forecasts[:, horizon+1]
        x = p-z0
        path = np.concatenate((z0[:,None], forecasts[:, 2:horizon+2]), axis=1)
        standard = initial_blocks({"n_eval":count, "trace":trace, "task":raw["task"]})
        stats = np.array(trace["primitive_mean_scale"])
        check(digest(stats) == trace["action_statistics_sha256"], "Wrong motor normalization")
        physical = standard[:, :horizon].reshape(count, horizon, 5, 2)*stats[1]+stats[0]
        # The forecast law has no argument for outcome, visibility, label,
        # membership of the next regime, or real future actions.
        before = learner.coefficients()
        fit = reference_fit(history, learner.config)
        check(all(abs(before[k]-v) < 1e-9 for k, v in fit.items()), "Incremental fit differs from full refit")
        full = learner.predict(torch.as_tensor(path, device=device), torch.as_tensor(physical, device=device))
        forecasts = {k:t.cpu().numpy() for k,t in full.items()}
        ref = {"longitudinal": x}
        ref.update({k: reference_directions(path, physical, k) for k in WRITERS})
        for name, y in forecasts.items():
            expected = p.copy()
            if name not in ("frozen", "transverse"):
                expected += fit["longitudinal"]*x
            if name in WRITERS or name == "transverse":
                column = "ring" if name == "transverse" else name
                expected += fit[column]*ref[column]
            check(np.allclose(expected, y, atol=1e-9, rtol=1e-9), "Forecast mismatch in "+name)
            check(np.all(np.linalg.norm(y-z0, axis=1)+1e-10 >= .5*np.linalg.norm(x, axis=1)),
                  "Violates displacement bound")
        forecasts["persistence"] = z0
        # Visibility and the terminal labels below only enter measurement,
        # after predicting every slot.
        step = horizon*5
        available = outcome["measurements"].get(str(step))
        lives = np.array(trace["live_steps"])
        idx = np.flatnonzero(lives >= step)
        y = np.empty((0, p.shape[1]), dtype=np.float64)
        if len(idx):
            check(available is not None and available["live"] == idx.tolist()
                  and available["ends"] == (lives[idx] == step).tolist(), "Visibility changed")
            y = array(available["embedding"]).astype(np.float64)
            check(y.shape == (len(idx), p.shape[1]), "Misaligned observation dimension")
            if step == 25 and (lives > 25).any():
                mask = lives[idx] > step
                live = unpack(trace["identity_latents"][1], int(mask.sum()))[:, 0]
                check(np.allclose(live, y[mask], atol=2e-5, rtol=2e-5), "Unpaired final image")
        else:
            check(available is None, "Imputed missing target")
        phase = item["segment"]
        panel = "cold" if prev_phase is None else ("boundary" if prev_phase != phase else "other")
        prev_phase = phase
        reports = {k:v[idx] for k,v in forecasts.items()}
        row = {"batch":item["batch"], "condition":item["hidden"], "part":panel, "size":count,
               "live":idx.tolist(), "endings":int((lives == step).sum()), "before":fit,
               "squared_errors":{k:np.square(v-y).mean(-1).tolist() for k,v in reports.items()},
               "movement":{k:np.square(v-z0[idx]).mean(-1).tolist() for k,v in reports.items()}}
        records.append(row)
        observations.append(y)
        for k,v in reports.items():
            predictions[k].append(v)
        learner.complete(torch.as_tensor(idx, device=device), torch.as_tensor(y, device=device))
        if len(idx):
            history.append(({k:v[idx] for k,v in ref.items()}, y-p[idx]))
    all_y = np.vstack(observations)
    scores = {name:retrieval(np.vstack(values), all_y) for name, values in predictions.items()}
    return {"horizon":horizon, "full":summary(records), "by_part":{
        k:summary([r for r in records if r["part"] == k]) for k in ("cold", "boundary", "other")},
        "actual_spectrum":spectrum(all_y), "predicted":scores, "records":records}


def collect(stream: Path, targets: Path, task: str, device: str, gpu_uuid: str) -> dict:
    results, files = {}, {}
    for seed in (0, 42, 3072):
        prefix = f"{task}-s{seed}"
        p = targets/f"identity-{seed}.json"
        observed = read(p)
        a,b = stream/f"{prefix}-identity.json", stream/f"{prefix}-direct.json"
        data = read(a)
        check(not observed["smoke"] and observed["scope"] == "development_first_plan_replay"
              and seed == observed["seed"] == data["train_seed"] and data["gpu"] == observed["gpu"] == gpu_uuid
              and task == observed["task"] == data["task"] and len(observed["rows"]) == 28
              and observed["identity_sha256"] == sha256_file(a) and observed["direct_sha256"] == sha256_file(b),
              "Wrong source data")
        verify_stream(data, read(b))
        for ident, value in observed["script_sha256"].items():
            check(sha256_file(ROOT/"experiments"/ident) == value, "Observation sources changed")
        files[p.name] = sha256_file(p)
        results[str(seed)] = {str(h):score_horizon(data, observed, h, device) for h in HORIZONS}
    combined = {}
    for h in map(str, HORIZONS):
        group = [s[h] for s in results.values()]
        rows = [r for g in group for r in g["records"]]
        combined[h] = {"full":summary(rows), "by_part":{
            k:summary([r for r in rows if r["part"] == k]) for k in ("cold", "boundary", "other")},
            "top1":{k:sum(g["predicted"][k]["top1"] for g in group) for k in group[0]["predicted"]}}
    dependencies = (Path(__file__), ROOT/"mqr/jepa/intact_response.py", ROOT/"mqr/jepa/intact_frame.py")
    return {"task":task, "device_uuid":gpu_uuid, "config":vars(ResponseConfig()),
            "scope":"development_replay_no_control", "by_weight":results, "aggregate":combined,
            "observations":files, "sources":{p.name:sha256_file(p) for p in dependencies}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream", type=Path)
    parser.add_argument("targets", type=Path)
    parser.add_argument("--task", choices=("tworoom", "pusht"), default="tworoom")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = collect(args.stream, args.targets, args.task, "cuda", bind_gpu())
    path = args.targets/"response.json"
    if path.exists() or args.verify:
        check(result == read(path), "Forecast audit changed")
    else:
        write_json(path, result)
    for h, row in result["aggregate"].items():
        print(h, row["full"]["n_observed"], row["full"]["mse"], row["top1"])


if __name__ == "__main__":
    main()
