"""Reconstruct the progress gate and both rotations without running a policy.

An active ring row must be identical to the always-on path and an inactive
row to the public Direct plan. A gate-only effect cannot identify memory.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intact_audit as raw
from analysis.mqr_jepa_intact_audit import check, digest, executed, paired, read
from analysis.mqr_jepa_intact_features import unpack
from analysis.mqr_jepa_intact_replan import axis
from experiments import mqr_jepa_intact_reset as reset
from experiments.mqr_jepa_intact_eval import DEFAULT_HOME, sha256_file, write_json

DRAWS = (32303, 32309, 32317, 32321, 32323, 32327)
ARMS = ("progress_ring", "progress_swap", "progress_sum", "progress_last",
        "progress_endpoint", "progress_always")


def independent_sources(home: Path, task: str, split: str, n: int, seeds: list[int]) -> dict:
    """Rebuild the 600-source panel using metadata from the original public file."""
    import h5py
    import hdf5plugin  # noqa: F401
    from sklearn.preprocessing import StandardScaler

    check(task == "pusht" and split == "dev" and n == 100 and tuple(seeds) == DRAWS,
          "Expected the six progress draws")
    name = raw.TASKS[task]
    with h5py.File(home / f"datasets/{name}.h5", "r") as f:
        ids = f["episode_idx" if "episode_idx" in f else "ep_idx"][:].ravel().astype(np.int64)
        times = f["step_idx"][:].ravel().astype(np.int64)
        lengths = f["ep_len"][:].ravel().astype(np.int64)
        starts = f["ep_offset"][:].ravel().astype(np.int64)
        actions = f["action"][:]
    official = {i for s in raw.EVAL for i, _ in raw.starts_from_rows(ids, times, s)}
    eligible = set(np.flatnonzero(lengths >= 26).tolist()) - official
    prior = set(np.random.default_rng(51211).choice(sorted(eligible), 400, replace=False).tolist())
    dev = np.random.default_rng(51231).choice(sorted(eligible - prior), 600, replace=False).tolist()
    all_ids = set(range(len(lengths)))
    train = sorted(all_ids - prior - official - set(dev))
    data = actions[np.isin(ids, train)]
    fit = StandardScaler().fit(data[np.isfinite(data).all(1)])
    facts = {}
    for j, seed in enumerate(seeds):
        test = sorted(dev[100*j:100*(j+1)])
        path = home / "cache" / f"progress-pusht-{seed}.json"
        check(read(path) == {"version": 1, "seed": 51231, "num_episodes": len(lengths),
                             "dataset_name": name, "episode_lengths_sha256": sha256(lengths.tobytes()).hexdigest(),
                             "splits": {"train": train, "val": sorted(all_ids-set(train)-set(test)), "test": test}},
              "Changed development source partition")
        pairs = raw.dev_starts(test, lengths, n, seed)
        history = np.zeros((n, 5, 2), dtype=np.float32)
        for index, (episode, t) in enumerate(pairs):
            start = starts[episode]
            k = min(t, 5)
            if k:
                history[index, -k:] = np.nan_to_num(actions[start+t-k:start+t])
        facts[seed] = {"starts": pairs, "initial_history_sha256": digest(history),
                       "manifest_sha256": sha256_file(path),
                       "action_statistics_sha256": digest(np.stack([fit.mean_, fit.scale_]))}
    return facts


def inputs(folder: Path, home: Path) -> dict:
    """Keep all standard source and budget checks for either evaluation sampler."""
    fresh = list(folder.glob("dev-pusht-*-e32303-direct.json"))
    if not fresh:
        return raw.audit(folder, home)
    with patch.object(raw, "source_facts", independent_sources):
        summary = raw.audit(folder, home)
    check(summary["train_seeds"] == list(raw.TRAIN) and set(summary["comparisons"]) == {"identity", *ARMS}
          and summary["n_cells"] == 18 and summary["actuator"] == "nominal", "Incomplete development panel")
    return summary


def plane(first: np.ndarray, now: np.ndarray, config: dict) -> tuple[float, np.ndarray, np.ndarray]:
    """Independent polar rotation of the harmonic direction and measured error."""
    mode = config["mode"].removeprefix("progress_")
    direction = first[-1] - first[0]
    if mode != "endpoint":
        if mode == "last":
            h = first[-1] - first[-2]
            scale = max(np.linalg.norm(first[1] - first[0]), 1.e-6)/np.sqrt(5)
            h = h / np.hypot(scale, np.linalg.norm(h))
            if np.linalg.norm(h) > 1.e-6:
                h = h / np.linalg.norm(h)
        else:
            h = axis(first, "replan_" + mode)
        if np.linalg.norm(h) > 1.e-6:
            w = config["harmonic"]
            direction = (1-w)*direction + w*np.linalg.norm(direction)*h
    err = now - first[-1]
    size = np.linalg.norm(direction)
    u = direction / max(size, 1.e-6)
    target = direction + err
    along = u @ target
    v = target - along*u
    v -= u*(u @ v)
    width = np.linalg.norm(v)
    if min(size, width, np.linalg.norm(err)) <= 1.e-6:
        return 0., u, v
    theta = min(config["max_angle"], np.arctan2(width, along))*config["gain"]
    return float(theta), u, v / width


def turn(x: np.ndarray, theta: float, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Apply a two-dimensional polar rotation in the recovered plane."""
    basis = np.stack([u, v])
    c, s = np.cos(theta), np.sin(theta)
    change = np.array([[c-1, -s], [s, c-1]])
    return x + basis.T @ (change @ (basis @ x))


def reconstruct(first: np.ndarray, second: np.ndarray, records: np.ndarray, cfg: dict) -> dict:
    """Check initial intent, carried predictions and all five [intent, adjusted, raw, rotated] rows."""
    check(first.shape == second.shape and first.ndim == 2 and first.shape[0] == 7
          and records.shape == (5, 4, first.shape[1]) and np.isfinite(records).all(), "Wrong trace layout")
    z, goal = second[0], second[1]
    check(np.allclose(first[1], goal, atol=1.e-4, rtol=1.e-4), "Changed goal at t=25")
    length = np.linalg.norm(goal - first[0])
    eligible = bool(length > 1.e-6 and np.linalg.norm(goal-z) > (4/5) * length)
    admitted = eligible or cfg["mode"] == "progress_always"
    angle, u, v = plane(first, z, cfg)
    if not admitted:
        angle = 0.
    error = 0.
    for j, (before, after, raw_prediction, prediction) in enumerate(records):
        actual = np.stack([before, after, prediction])
        expected = np.stack([goal-z, turn(before, -angle, u, v), z+turn(raw_prediction-z, angle, u, v)])
        check(np.allclose(actual, expected, rtol=2.e-5, atol=1.e-5), "Intent or forecast rotation changed")
        if not admitted:
            check(np.array_equal(before, after) and np.array_equal(raw_prediction, prediction)
                  and np.array_equal(second[j+2], prediction), "Closed gate changed the raw forecast")
        error = max(error, float(np.max(np.abs(actual - expected))))
        z = prediction
    return {"eligible": eligible, "admitted": admitted, "angle": angle, "error": error}


def branches(reference: dict, proposed: dict, slots: list[int]) -> None:
    """Demand exact plans, physical commands, stops and scores for the selected branch."""
    if not slots:
        return
    a, b = reference["trace"], proposed["trace"]
    x, y = executed(reference), executed(proposed)
    hashes = [dict(zip(r["solver_calls"][1]["slots"], r["solver_calls"][1]["per_slot_sha256"]))
              for r in (a, b)]
    for i in slots:
        n = a["live_steps"][i]
        check(hashes[0][i] == hashes[1][i] and b["live_steps"][i] == n
              and x[:n, i].tobytes() == y[:n, i].tobytes()
              and reference["episode_successes"][i] == proposed["episode_successes"][i],
              "Selected branch diverged from the corresponding full rollout")


def cell(rows: dict, home: Path) -> dict:
    base, identity = rows["direct"], rows["identity"]
    paired(base, identity)
    for row in rows.values():
        reset.validate(row, base.get("paired_reset"))
    slots = [i for i, n in enumerate(base["trace"]["live_steps"]) if n > 25]
    if slots:
        x, y = identity["trace"]["identity_latents"]
        first, now = unpack(x, base["n_eval"])[slots], unpack(y, len(slots))
    result, common = {}, None
    check(set(ARMS) <= set(rows), "Need all matched gate controls")
    for mode in ARMS:
        r = rows[mode]
        cfg = r["adapter"]
        sources = {p: sha256_file(ROOT/p) for p in
                   ("mqr/jepa/intact_progress.py", "experiments/mqr_jepa_intact_progress.py")}
        if r["split"] == "dev" and r["eval_seed"] == 32171 and r["task"] == "pusht":
            path = "experiments/mqr_jepa_intact_progress.py"
            if cfg["sources"].get(path) == "bdcd83e4ecc4c8247d1d87caf26ef5cd3bd0452d33b4eef3f50aa2d971bbc423":
                sources[path] = sha256_file(home/"source/progress-v1"/path)
        check(cfg == {"mode": mode, "gain": .5, "harmonic": .75, "max_angle": 1.05, "sources": sources},
              "Different progress control")
        counts = paired(base, r)
        plans = r["trace"]["plans"]
        check(not {"rotation_trace", "eligible", "admitted", "rotation_angle"}.intersection(plans[0]),
              "Premature intervention")
        result[mode] = dict(counts, eligible=0, admitted=0, max_error=0., max_angle_error=0.)
        if not slots:
            continue
        p = plans[1]
        check(p["slots"] == slots, "Survivor order changed")
        if mode in ("progress_ring", "progress_swap", "progress_always"):
            check(0. <= p["max_path_norm2_error"] <= 1.e-5, "Lost path isometry")
        records = np.array(p["rotation_trace"])
        check(records.shape == (5, 4, len(slots), first.shape[-1]), "Wrong number of replan inputs")
        rows2 = [reconstruct(a, b, records[:, :, i], cfg) for i, (a, b) in enumerate(zip(first, now))]
        eligible = [v["eligible"] for v in rows2]
        admitted = [v["admitted"] for v in rows2]
        check(p["eligible"] == eligible and p["admitted"] == admitted and
              (common is None or common == eligible), "Gate used a different input")
        common = eligible
        angles = np.array([r["angle"] for r in rows2])
        err = np.abs(angles - np.array(p["rotation_angle"]))
        check(err.max() <= 1.e-5 and counts["nonzero_updates"] == int((angles > 1.e-6).sum()),
              "Wrong count or size of rotations")
        branches(base, r, [s for s, on in zip(slots, admitted) if not on])
        if mode == "progress_ring":
            branches(rows["progress_always"], r, [s for s, on in zip(slots, admitted) if on])
        if mode == "progress_always" and "path_ring" in rows:
            branches(rows["path_ring"], r, slots)
        result[mode].update(eligible=sum(eligible), admitted=sum(admitted),
                            max_error=max(v["error"] for v in rows2), max_angle_error=float(err.max()))
    direct = np.array(base["episode_successes"])
    diff = np.array(rows["progress_always"]["episode_successes"]) - direct
    mask = np.zeros(len(diff), bool)
    if slots:
        mask[slots] = common
    check(np.array_equal(direct+mask*diff, rows["progress_ring"]["episode_successes"]), "Selection mismatch")
    return {"arms": result, "eligible_slots": np.flatnonzero(mask).tolist(), "selection": {
        "rescues_retained": int(((diff > 0) & mask).sum()), "harms_retained": int(((diff < 0) & mask).sum()),
        "rescues_missed": int(((diff > 0) & ~mask).sum()), "harms_avoided": int(((diff < 0) & ~mask).sum())}}


def report(folder: Path, home: Path) -> dict:
    summary = inputs(folder, home)
    check(summary == read(folder / "summary.json"), "Changed panel summary")
    data = {}
    for path in sorted(folder.glob("*-s*-e*-direct.json")):
        key = path.stem.removesuffix("-direct")
        rows = {m: read(folder / f"{key}-{m}.json") for m in ("direct", *summary["comparisons"])}
        data[key] = cell(rows, home)
    overall = Counter()
    for value in data.values():
        overall.update(value["selection"])
    return {"cells": data, "selection": dict(overall),
            "script_sha256": sha256_file(Path(__file__)), "summary_sha256": sha256_file(folder/"summary.json")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--home", type=Path, default=DEFAULT_HOME)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    for suffix, fn in (("summary", inputs), ("progress_replay", report)):
        path = args.folder / (suffix + ".json")
        out = fn(args.folder, args.home)
        if args.verify or path.exists():
            check(read(path) == out, f"Changed {suffix}")
        else:
            write_json(path, out)
    print(out["selection"])
    for mode in ARMS:
        totals = [v["arms"][mode] for v in out["cells"].values()]
        print(mode, {k: sum(v[k] for v in totals) for k in ("admitted", "rescued", "harmed", "changed_executed")},
              max(v["max_error"] for v in totals))


if __name__ == "__main__":
    main()
