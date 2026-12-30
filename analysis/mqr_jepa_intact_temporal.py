"""Reconstruct the time-weighted and axial interventions on fresh PushT development data."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intact_audit as raw
from analysis import mqr_jepa_intact_progress as gate
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_intact_features import unpack
from analysis.mqr_jepa_intact_outcomes import analyze, load_rows
from analysis.mqr_jepa_intact_replan import axis
from experiments import mqr_jepa_intact_temporal as run
from experiments.mqr_jepa_intact_eval import DEFAULT_HOME, sha256_file, write_json


def sources(home: Path, task: str, split: str, n: int, seeds: list[int]) -> dict:
    """Rebuild the action history, eligible sources and standardizer independently of the runner."""
    import h5py
    import hdf5plugin  # noqa: F401
    from sklearn.preprocessing import StandardScaler

    draws = (32501, 32603, 32707, 32813, 32917, 33023)
    check(task == "pusht" and split == "dev" and n == 100 and tuple(seeds) == draws, "Unplanned draw")
    with h5py.File(home/"datasets/pusht_expert_train.h5", "r") as f:
        ids, t, lengths, offsets = (f[k][:].ravel().astype(np.int64) for k in
                                   ("episode_idx", "step_idx", "ep_len", "ep_offset"))
        u = f["action"][:]
    available = set(np.flatnonzero(lengths > 25))
    official = {e for s in (0, 1, 42) for e, _ in raw.starts_from_rows(ids, t, s)}
    old = set(np.random.default_rng(51211).choice(sorted(available-official), 400, replace=False))
    selection = set(np.random.default_rng(51231).choice(sorted(available-official-old), 600, replace=False))
    public = list((home/"CLEAR-LeWM/manifests/v0.8/pusht").glob("*-n100.json"))
    check(len(public) == 6, "Expected six public manifests")
    for level in ("strict", "moderate"):
        path = home/"cache"/f"temporal-exclude-{level}.json"
        check(sha256_file(path) == run.DIAGNOSTICS[level], "Interface exclusion changed")
        public.append(path)
    forbidden = official | old | selection | {r["episode_id"] for p in public for r in read(p)["pairs"]}
    fresh = np.random.default_rng(51247).choice(sorted(available-forbidden), 600, replace=False).tolist()
    all_ids = set(range(len(lengths)))
    train = sorted(all_ids - forbidden - set(fresh))
    chosen = u[np.isin(ids, train)]
    scaler = StandardScaler().fit(chosen[np.isfinite(chosen).all(axis=1)])
    result, reset_seeds = {}, set()
    for k, seed in enumerate(draws):
        test = sorted(fresh[100*k:100*(k+1)])
        path = home/"cache"/f"temporal-pusht-{seed}.json"
        check(read(path) == dict(version=1, seed=51247, num_episodes=len(lengths),
                                 dataset_name="pusht_expert_train",
                                 episode_lengths_sha256=sha256(lengths.tobytes()).hexdigest(),
                                 splits=dict(train=train, val=sorted(all_ids-set(train)-set(test)), test=test)),
              "Changed source partition")
        pairs = raw.dev_starts(test, lengths, 100, seed)
        history = np.zeros((100, 5, 2), dtype=np.float32)
        reset_seeds.update(range(seed, seed+100))
        for ix, (ep, step) in enumerate(pairs):
            i = offsets[ep]+step
            if step:
                count = min(5, step)
                history[ix, -count:] = np.nan_to_num(u[i-count:i])
        result[seed] = dict(starts=pairs, initial_history_sha256=digest(history), manifest_sha256=sha256_file(path),
                            action_statistics_sha256=digest(np.stack([scaler.mean_, scaler.scale_])))
    check(len(set(fresh)) == len(reset_seeds) == 600 and not (set(fresh) & forbidden), "Duplicate origins")
    return result


def matrix(first: np.ndarray, observed: np.ndarray, mode: str) -> tuple:
    """Independent float64 fit and dense matrix construction for a single survivor."""
    check(first.shape == (7, len(observed)) and mode in run.temporal.MODES, "Unexpected first plan")
    initial, goal = first[:2]
    size = np.linalg.norm(goal-initial)
    on = bool(size > 1.e-6 and np.linalg.norm(goal-observed) > .8*size)
    unit = np.eye(len(initial))
    if not on:
        return False, 0., 1., unit, unit
    if mode in ("temporal_early", "temporal_recent", "temporal_scaled_recent"):
        dx = np.diff(first[[0, 2, 3, 4, 5, 6]], axis=0)
        v = dx / np.sqrt((size**2/5)+(dx*dx).sum(1, keepdims=True))
        w = np.arange(1., 6.)
        weighted = (w[::-1] if mode == "temporal_early" else w) @ v
        norm = np.linalg.norm(weighted)
        h = weighted/norm if norm > 1.e-6 else np.zeros_like(weighted)
    else:
        h = axis(first, "replan_ring")
    displacement = first[-1]-initial
    d = (displacement if not np.any(h) else
         .25*displacement + .75*np.linalg.norm(displacement)*h)
    e = observed-first[-1]
    length = np.linalg.norm(d)
    if min(length, np.linalg.norm(e)) <= 1.e-6:
        return True, 0., 1., unit, unit
    u = d/length
    target = d+e
    ratio = np.linalg.norm(target)/length
    g = np.sqrt(np.clip(ratio, .5, 2.)) if mode in (
        "temporal_scaled_recent", "temporal_scaled_ring", "temporal_magnitude") else 1.
    cross = e-(e@u)*u
    width = np.linalg.norm(cross)
    theta, q = 0., unit
    if width > 1.e-6 and mode != "temporal_magnitude":
        v = cross/width
        theta = .5*min(1.05, np.arctan2(width, target@u))
        basis = np.stack((u, v)).T
        c, s = np.cos(theta), np.sin(theta)
        q = unit + basis @ np.array([[c-1, -s], [s, c-1]]) @ basis.T
    forward = q @ (unit+(g-1.)*np.outer(u, u))
    # Independent inverse catches the noncommuting order of the two factors.
    inverse = np.linalg.inv(forward)
    check(np.linalg.norm(inverse@forward-unit) < 1.e-8 and
          .5-1.e-8 <= g*g <= 2.+1.e-8, "Ill-conditioned map")
    return True, float(theta), float(g), forward, inverse


def replay(first: np.ndarray, second: np.ndarray, trace: np.ndarray, mode: str) -> dict:
    """Require the intent and each propagated prediction to agree with the same fixed map."""
    if mode.startswith("progress_"):
        return dict(gate.reconstruct(first, second, trace, dict(mode=mode, harmonic=.75, gain=.5, max_angle=1.05)),
                    scale=1.)
    check(first.shape == second.shape and trace.shape == (5, 4, first.shape[1])
          and np.allclose(first[1], second[1], rtol=1.e-4, atol=1.e-4), "Unpaired goal or command trace")
    z, goal = second[0], second[1]
    active, theta, scale, a, inv = matrix(first, z, mode)
    maximum = 0.
    for k, (before, after, raw_pred, pred) in enumerate(trace):
        actual = np.stack((before, after, pred))
        expected = np.stack((goal-z, inv@before, z+a@(raw_pred-z)))
        check(np.allclose(actual, expected, rtol=2.e-5, atol=1.e-5), "Incorrect intent or propagation")
        maximum = max(maximum, float(np.max(np.abs(actual-expected))))
        if not active:
            check(np.array_equal(before, after) and np.array_equal(raw_pred, pred)
                  and np.array_equal(second[k+2], pred), "Drift on a closed gate")
        z = pred
    return dict(admitted=active, scale=scale, angle=theta, error=maximum)


def cell(rows: dict) -> dict:
    check(set(rows) == set(run.ARMS), "Incomplete controls")
    base = rows["direct"]
    identity = rows["identity"]
    raw.paired(base, identity)
    for r in rows.values():
        run.reset.validate(r, base["paired_reset"])
    live = np.flatnonzero(np.array(base["trace"]["live_steps"]) > 25).tolist()
    if live:
        x, y = identity["trace"]["identity_latents"]
        first, now = unpack(x, base["n_eval"])[live], unpack(y, len(live))
    counts = {}
    admitted = None
    for name in run.ARMS[2:]:
        r = rows[name]
        expected = (run.progress.ProgressConfig(name) if name.startswith("progress_")
                    else run.config(mode=name, gain=.5, harmonic=.75, steer_intent=True, steer_prediction=True))
        check(r["adapter"] == asdict(expected), "Wrong method, sources or gain")
        plans = r["trace"]["plans"]
        check(not set(plans[0]).intersection({"rotation_trace", "eligible", "admitted", "axial_scale"}),
              "Premature feedback")
        amounts = raw.paired(base, r)
        counts[name] = dict(amounts, admitted=0, max_replay_error=0.)
        if not live:
            continue
        p = plans[1]
        check(p["slots"] == live, "Unpaired survivors")
        if name in ("progress_ring", "progress_swap", "temporal_scaled_ring", "temporal_magnitude"):
            check(0. <= p["max_path_norm2_error"] < 1.e-5, "Non-isometric path")
        trace = np.array(p["rotation_trace"])
        check(trace.shape == (5, 4, len(live), now.shape[-1]), "Wrong trace layout")
        rec = [replay(a, b, trace[:, :, j], name) for j, (a, b) in enumerate(zip(first, now, strict=True))]
        active = [v["admitted"] for v in rec]
        check(p["admitted"] == p["eligible"] == active and (admitted is None or active == admitted),
              "Different gate")
        admitted = active
        gate.branches(base, r, [slot for slot, use in zip(live, active, strict=True) if not use])
        scale = np.array([v["scale"] for v in rec])
        angle = np.array([v["angle"] for v in rec])
        check(("axial_scale" in p) == (name in run.temporal.SCALED)
              and np.allclose(scale, p.get("axial_scale", 1.), rtol=0., atol=1.e-5)
              and np.allclose(angle, p["rotation_angle"], rtol=0., atol=1.e-5)
              and int(np.sum((angle > 1.e-6) | (np.abs(scale-1.) > 1.e-6))) == amounts["nonzero_updates"],
              "Incorrect map or exposure")
        counts[name].update(admitted=sum(active), max_replay_error=max(r["error"] for r in rec))
    if live:
        for x, y in (("progress_ring", "temporal_scaled_ring"), ("temporal_recent", "temporal_scaled_recent")):
            check(rows[x]["trace"]["plans"][1]["rotation_angle"] == rows[y]["trace"]["plans"][1]["rotation_angle"],
                  "Magnitude comparison changed orientation")
        check(rows["temporal_magnitude"]["trace"]["plans"][1]["axial_scale"] ==
              rows["temporal_scaled_ring"]["trace"]["plans"][1]["axial_scale"], "Different gains")
    return counts


def audit(directory: Path, *, smoke: bool = False) -> dict:
    if smoke:
        results = raw.audit(directory, DEFAULT_HOME)
    else:
        with patch.object(raw, "source_facts", sources):
            results = raw.audit(directory, DEFAULT_HOME)
    check(results["train_seeds"] == ([3072] if smoke else list(raw.TRAIN))
          and results["eval_seeds"] == (list(run.SMOKE) if smoke else list(run.DRAWS))
          and results["n_eval"] == (12 if smoke else 100) and results["tasks"] == ["pusht"]
          and results["split"] == "dev" and results["actuator"] == "nominal", "Missing planned trials")
    records = {}
    for path in sorted(directory.glob("dev-*-s*-e*-direct.json")):
        prefix = path.name.removesuffix("-direct.json")
        records[prefix] = cell({m: read(directory/f"{prefix}-{m}.json") for m in run.ARMS})
    report = dict(scope="wiring_only" if smoke else "fresh_pusht_development", inputs=results, cells=records,
                  source=sha256_file(Path(__file__)))
    if not smoke:
        names = [m for m in run.ARMS if m != "identity"]
        data = load_rows(directory, names)
        report["comparisons"] = {candidate: analyze(data, candidate, [m for m in names[1:] if m != candidate])
                                 for candidate in ("progress_ring", "temporal_scaled_ring")}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    folder = args.smoke or run.OUTPUT
    path = folder/"temporal_summary.json"
    result = audit(folder, smoke=bool(args.smoke))
    if path.exists() or args.verify:
        check(result == read(path), "Different reconstruction")
    else:
        write_json(path, result)
    if args.smoke:
        print("Interface and all control transforms verified")
    else:
        for m, r in result["comparisons"].items():
            for ref, stats in r["comparisons"].items():
                print(m, ref, stats["overall"], stats["training_sign_flip_p_two"])


if __name__ == "__main__":
    main()
