"""Replay live PushT block control independently from actions, observations and latent logs."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intact_audit as raw
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_intact_features import unpack
from analysis.mqr_jepa_intact_guarded import inverse_transform
from analysis.mqr_jepa_intact_outcomes import analyze, load_rows
from analysis.mqr_jepa_intact_recovery import initial_states, simulate
from analysis.mqr_jepa_intact_transport import plan
from analysis.mqr_jepa_visual_blocks import reference
from experiments import mqr_jepa_block_control as run
from experiments.mqr_jepa_intact_eval import DEFAULT_HOME, sha256_file, write_json


def sources(home: Path, task: str, split: str, n: int, seeds: list[int]) -> dict:
    """Recover every exclusion from the original episode table and independent draws."""
    import h5py
    import hdf5plugin  # noqa: F401
    from sklearn.preprocessing import StandardScaler

    draws = (33127, 33229, 33331, 33433, 33539, 33641)
    check(task == "pusht" and split == "dev" and n == 100 and tuple(seeds) == draws, "Unplanned draw")
    with h5py.File(home/"datasets/pusht_expert_train.h5", "r") as f:
        ids, t, lengths, offsets = (f[k][:].ravel().astype(np.int64) for k in
                                   ("episode_idx", "step_idx", "ep_len", "ep_offset"))
        u = f["action"][:]
    available = set(np.flatnonzero(lengths > 25))
    excluded = {e for s in (0, 1, 42) for e, _ in raw.starts_from_rows(ids, t, s)}
    for seed, count in ((51211, 400), (51231, 600)):
        excluded.update(np.random.default_rng(seed).choice(sorted(available-excluded), count, replace=False))
    public = list((home/"CLEAR-LeWM/manifests/v0.8/pusht").glob("*-n100.json"))
    check(len(public) == 6, "Expected six public manifests")
    for level, expected in run.prior.DIAGNOSTICS.items():
        path = home/"cache"/f"temporal-exclude-{level}.json"
        check(sha256_file(path) == expected, "Interface exclusions changed")
        public.append(path)
    excluded.update(r["episode_id"] for p in public for r in read(p)["pairs"])
    excluded.update(np.random.default_rng(51247).choice(sorted(available-excluded), 600, replace=False))
    fresh = np.random.default_rng(51259).choice(sorted(available-excluded), 600, replace=False).tolist()
    all_ids = set(range(len(lengths)))
    train = sorted(all_ids - excluded - set(fresh))
    chosen = u[np.isin(ids, train)]
    scaler = StandardScaler().fit(chosen[np.isfinite(chosen).all(axis=1)])
    result, resets = {}, set()
    for k, seed in enumerate(draws):
        test = sorted(fresh[100*k:100*(k+1)])
        path = home/"cache"/f"live-blocks-pusht-{seed}.json"
        check(read(path) == dict(version=1, seed=51259, num_episodes=len(lengths),
                                 dataset_name="pusht_expert_train",
                                 episode_lengths_sha256=sha256(lengths.tobytes()).hexdigest(),
                                 splits=dict(train=train, val=sorted(all_ids-set(train)-set(test)), test=test)),
              "Changed source partition")
        pairs = raw.dev_starts(test, lengths, 100, seed)
        history = np.zeros((100, 5, 2), dtype=np.float32)
        resets.update(range(seed, seed+100))
        for ix, (ep, step) in enumerate(pairs):
            i = offsets[ep]+step
            if step:
                count = min(5, step)
                history[ix, -count:] = np.nan_to_num(u[i-count:i])
        result[seed] = dict(starts=pairs, initial_history_sha256=digest(history), manifest_sha256=sha256_file(path),
                            action_statistics_sha256=digest(np.stack([scaler.mean_, scaler.scale_])))
    check(len(set(fresh)) == len(resets) == 600 and not set(fresh) & excluded, "Repeated sources")
    return result


def coefficients(first: np.ndarray, second: np.ndarray, u: np.ndarray, mode: str) -> tuple:
    """Alternate least-squares solution and signed physical-norm matching for one trajectory."""
    if mode == "block_median":
        return np.asarray(run.control.MEDIAN), 0.
    method = "ring" if mode == "block_equal" else mode.removeprefix("block_")
    alpha, angle, _, _ = reference(first, second, method, 0)
    if mode == "block_equal":
        x = u.astype(float).reshape(5, -1)
        change = x*alpha[:, None]
        scale = np.linalg.norm(change)/np.linalg.norm(x) if x.any() else 0.
        alpha = np.full(5, scale if np.vdot(x, change) >= 0 else -scale)
    return alpha, angle


def roundtrip(nominal: np.ndarray, stats: np.ndarray, alpha: np.ndarray) -> tuple:
    """Match the two fp32 writes in each direction and preserve untouched blocks."""
    n = len(nominal)
    check(nominal.shape == (n, 25, 2) and nominal.dtype == np.float32 and stats.shape == (2, 2)
          and np.all(stats[1] > 0) and alpha.shape == (n, 5) and (abs(alpha) <= .5).all(),
          "Nonphysical plan or scale")
    commands = inverse_transform(nominal, stats)
    mask = alpha.repeat(5, axis=1)
    physical = (commands*(1.+mask[:, :, None])).astype(np.float32)
    standardized = physical.copy()
    standardized -= stats[0]
    standardized /= stats[1]
    standardized[mask == 0] = nominal[mask == 0]
    actual = inverse_transform(standardized, stats)
    delta = actual.astype(float)-commands
    return standardized, commands, actual, np.square(delta).sum((1, 2)), float(abs(actual-physical).max())


def issued(row: dict, slots: list[int], expected: np.ndarray) -> None:
    """Check every command sent before success or timeout, with no post-stop extrapolation."""
    sent = raw.executed(row)
    for i, seq in zip(slots, expected, strict=True):
        stop = row["trace"]["live_steps"][i]
        check(np.array_equal(seq[:stop-25], sent[25:stop, i]), "Changed physical commands")


def replay(payload: tuple) -> int:
    state, seed, episodes = payload
    seen = {}
    for success, stop, actions in episodes:
        check(len(actions) == stop and np.isfinite(actions).all(), "Invalid prefix")
        key = (stop, actions.tobytes())
        if key not in seen:
            padded = np.full((50, 2), np.nan, dtype=actions.dtype)
            padded[:stop] = actions
            seen[key] = simulate(state, seed, padded[:25], padded[25:])
        check(seen[key] == (bool(success), stop), "Unreproducible first success")
    return len(seen)


def exposure(ref: dict, candidate: dict) -> dict:
    """Magnitude on the prefix observable under both policies, and actual box violations."""
    a, b = map(raw.executed, (ref, candidate))
    n = min(len(a), len(b))
    valid = np.isfinite(b).all(-1)
    joint = valid[:n] & np.isfinite(a[:n]).all(-1)
    energy = np.square(a[:n][joint].astype(float)-b[:n][joint]).sum()
    return dict(executed_peak=float(abs(b[valid]).max()), issued_outside=int((abs(b[valid]) > 1.).any(-1).sum()),
                joint_steps_after_25=int(joint[25:].sum()), joint_energy=float(energy))


def cell(rows: dict, pool: ProcessPoolExecutor) -> dict:
    check(set(rows) == set(run.ARMS), "Incomplete controls")
    base = rows["direct"]
    identity = rows["identity"]
    raw.paired(base, identity)
    n = base["n_eval"]
    for r in rows.values():
        run.reset.validate(r, base["paired_reset"])
    logs = identity["trace"]["identity_latents"]
    x = unpack(logs[0], n)
    live = np.flatnonzero(np.array(base["trace"]["live_steps"]) > 25).tolist()
    if live:
        y = unpack(logs[1], len(live))
        check(np.allclose(x[live, 1], y[:, 1], atol=1.e-4, rtol=1.e-4), "Goal encoding changed")
    records = {"direct": exposure(base, base)}
    energies = {}
    for name in run.ARMS[2:]:
        row = rows[name]
        amounts = raw.paired(base, row)
        check(row["adapter"] == asdict(run.BlockConfig(name, .5, .75, False, False)), "Wrong controls")
        t = row["trace"]
        stats = np.asarray(t["primitive_mean_scale"])
        check(digest(stats) == t["action_statistics_sha256"], "Changed action normalization")
        uses_history = name not in ("block_identity", "block_median")
        first = t["plans"][0]
        check(first["persistent_path_bytes"] == (x.size*4 if uses_history else 0)
              and "alpha" not in first and "standardized" not in first, "Premature access")
        for p, z, call in zip(t["plans"], logs, base["trace"]["solver_calls"], strict=True):
            check(p["path_sha256"] == z["sha256"] and p["nominal_sha256"] == call["plan_sha256"],
                  "Neural plan changed before correction")
        info = records[name] = dict(**amounts, **exposure(base, row))
        if not live:
            continue
        p = t["plans"][1]
        check(p["first_path_used"] is uses_history and p["second_path_used"] == (name != "block_median")
              and p["slots"] == live, "Wrong observations")
        nominal = plan(p["nominal"], base["trace"]["solver_calls"][1])
        revised = plan(p["standardized"], t["solver_calls"][1])
        physical = inverse_transform(nominal, stats)
        issued(base, live, physical)
        alpha, ang = zip(*(coefficients(a, b, u, name) for a, b, u in zip(x[live], y, physical, strict=True)))
        check(np.allclose(p["alpha"], alpha, atol=1.e-10, rtol=1.e-9)
              and np.allclose(p["angle"], ang, atol=1.e-10, rtol=1.e-9), "Incorrect amplitude or orientation")
        # Use validated logged coefficients to disambiguate fp32 rounding at half an ULP.
        z, old, updated, energy, rounding = roundtrip(nominal, stats, np.array(p["alpha"]))
        check(np.array_equal(revised, z) and np.array_equal(energy, p["energy"])
              and rounding == p["peak_rounding"] and float(abs(old).max()) == p["nominal_peak"]
              and float(abs(updated).max()) == p["revised_peak"] and int((energy > 0.).sum()) == p["nonzero_updates"],
              "Wrong physical plan or magnitude")
        issued(row, live, updated)
        energies[name] = energy
        info.update(plan_energy=float(energy.sum()), rounding=rounding,
                    nominal_peak=p["nominal_peak"], revised_peak=p["revised_peak"],
                    outside_nominal=int((abs(old) > 1.).any(-1).sum()),
                    outside_revised=int((abs(updated) > 1.).any(-1).sum()))
    if live:
        a, b = energies["block_ring"], energies["block_equal"]
        check(np.allclose(a, b, atol=1.e-8, rtol=2.e-6), "Per-origin energy mismatch")
        records["max_energy_gap"] = float(abs(a-b).max())
    prefix = {}
    for name in run.ARMS[2:]:
        prefix[name] = raw.paired(rows[name], rows["block_ring"])
    # Identical issued sequences from the same reset are simulated once.
    states = initial_states(base, DEFAULT_HOME)
    issued_log = [(r, raw.executed(r)) for r in rows.values()]
    data = []
    for i, state in enumerate(states):
        episodes = [(r["episode_successes"][i], r["trace"]["live_steps"][i],
                     a[:r["trace"]["live_steps"][i], i]) for r, a in issued_log]
        data.append((state, base["eval_seed"]+i, episodes))
    return dict(arms=records, ring_vs_controls=prefix, physical_replays=sum(pool.map(replay, data)),
                episodes=n*len(rows))


def audit(folder: Path, smoke: bool, workers: int) -> dict:
    draws = [32171] if smoke else list(run.DRAWS)
    train = [3072] if smoke else list(raw.TRAIN)
    files = {f"dev-pusht-s{s}-e{d}-{m}.json" for s in train for d in draws for m in run.ARMS}
    check({p.name for p in folder.glob("*-s*-e*-*.json")} == files, "Require all scheduled runs")
    run.verify_medians()
    with patch.object(raw, "source_facts", raw.source_facts if smoke else sources):
        inputs = raw.audit(folder, DEFAULT_HOME)
    check(inputs["train_seeds"] == train and inputs["eval_seeds"] == draws and inputs["tasks"] == ["pusht"]
          and inputs["n_eval"] == (12 if smoke else 100) and inputs["split"] == "dev"
          and inputs["actuator"] == "nominal", "Unscheduled input")
    records = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for s in train:
            for d in draws:
                prefix = f"dev-pusht-s{s}-e{d}"
                records[prefix] = cell({m: read(folder/f"{prefix}-{m}.json") for m in run.ARMS}, pool)
                print("Verified", prefix, flush=True)
    source = [Path(__file__), ROOT/"experiments/mqr_jepa_intact_progress.py", ROOT/"analysis/mqr_jepa_visual_blocks.py",
              *(ROOT/f"analysis/mqr_jepa_intact_{m}.py" for m in ("guarded", "recovery", "replan", "outcomes", "audit"))]
    output = dict(scope="interface_only" if smoke else "held_apart_live_development", cells=records, inputs=inputs,
                  median_source=sha256_file(run.SUPPORT), sources={p.name: sha256_file(p) for p in source})
    if not smoke:
        names = [m for m in run.ARMS if m != "identity"]
        summary = analyze(load_rows(folder, names), "block_ring", names[2:])
        output.update(study=summary, sources_used=600, overlap_with_prior_control_sources=0)
    return output


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = p.parse_args()
    folder = args.smoke or run.OUTPUT
    path = folder/"live_summary.json"
    result = audit(folder, bool(args.smoke), args.workers)
    if path.exists() or args.verify:
        check(result == read(path), "Different live results")
    else:
        write_json(path, result)
    for ref, r in result.get("study", {}).get("comparisons", {}).items():
        print("block_ring", ref, r["overall"], r["training_sign_flip_p_two"])


if __name__ == "__main__":
    main()
