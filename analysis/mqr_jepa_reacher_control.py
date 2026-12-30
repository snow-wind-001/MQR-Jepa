"""Check camera transforms, physical execution and matched controls for Reacher development."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intact_audit as raw
from analysis import mqr_jepa_intact_progress as progress
from analysis.mqr_jepa_intact_audit import check, digest, paired, read, source_facts
from analysis.mqr_jepa_intact_features import unpack
from analysis.mqr_jepa_intact_outcomes import analyze, conditional_clusters as raw_clusters, load_rows
from analysis.mqr_jepa_reacher_calibration import decode
from experiments import mqr_jepa_reacher_control as run
from experiments.mqr_jepa_intact_eval import DEFAULT_HOME as HOME, sha256_file, write_json
from mqr.jepa.reacher_control import intervention

DRAW = 34031


def sources(home: Path, task: str, split: str, n: int, seeds: list[int]) -> dict:
    """Restore the exact action history and original scaler, independently reselect test rows."""
    import h5py
    import hdf5plugin  # noqa: F401

    check((task, split, n, seeds) == ("reacher", "dev", 100, [DRAW]), "Unexpected sample")
    pool = read(home/"cache/dev-v2-reacher-400.json")["splits"]
    base = source_facts(home, task, split, n, [32171])[32171]
    with h5py.File(home/"datasets/reacher.h5") as f:
        lengths, offsets, u = (f[k][:] for k in ("ep_len", "ep_offset", "action"))
    calibration, probe, _ = run.calibration.study.split(lengths)
    blocked = {e for e, _ in calibration+probe+base["starts"]}
    for f in (home/"CLEAR-LeWM/manifests/v0.8/reacher").glob("*-n100.json"):
        blocked.update(r["episode_id"] for r in read(f)["pairs"])
    candidates = sorted(set(pool["test"])-blocked)
    chosen = sorted(np.random.default_rng(51307).choice(candidates, n, replace=False).tolist())
    path = home/"cache/reacher-views-34031.json"
    manifest = read(path)
    check(manifest == dict(read(home/"cache/dev-v2-reacher-400.json"), seed=51307,
          splits=dict(train=pool["train"], val=sorted(set(pool["test"]+pool["val"])-set(chosen)), test=chosen)),
          "Changed source partition")
    pairs = raw.dev_starts(chosen, lengths, n, DRAW)
    history = np.zeros((n, 5, 2), dtype=np.float32)
    for i, (ep, t) in enumerate(pairs):
        j = offsets[ep]+t
        if t:
            k = min(5, t)
            history[i, -k:] = np.nan_to_num(u[j-k:j])
    return {DRAW: dict(base, manifest_sha256=sha256_file(path), starts=pairs,
                       initial_history_sha256=digest(history))}


def camera_pair(a: dict, b: dict) -> dict:
    """Only transformed pixels at t=25 may differ. The full image check runs in check_images."""
    ta, tb = a["trace"], b["trace"]
    check(len(ta["camera"]) == len(tb["camera"]) == len(ta["solver_calls"]) == len(tb["solver_calls"]),
          "Incomplete camera observations")
    calls = []
    for j, (x, y) in enumerate(zip(ta["camera"], tb["camera"], strict=True)):
        other = tb["solver_calls"][j]
        check(x["t"] == y["t"] == 25*j and x["slots"] == y["slots"] == other["slots"]
              and x["raw"] == y["raw"] and (j or x["raw"] == x["final"] == y["final"]),
              "Different physical camera or initial intervention")
        images = ta["solver_calls"][j]["inputs"]["pixels"]
        if x["final"] == y["final"]:
            check(other["inputs"]["pixels"] == images, "Pixel tensor changed unexpectedly")
        # Compare all other inputs/budget and actual commands with the existing shared audit.
        calls.append(dict(other, inputs=dict(other["inputs"], pixels=images)))
    return paired(a, dict(b, trace=dict(tb, solver_calls=calls)))


def expected_image(view: str, current: np.ndarray, old: np.ndarray, field: np.ndarray) -> tuple:
    if view == "spatial":
        return np.clip(np.rint(current.astype(float)+field), 0, 255).astype(np.uint8), None
    if view == "local":
        out = []
        preserved = []
        for frame, previous in zip(current, old, strict=True):
            residual = np.abs(frame.astype(int)-previous).max(-1)
            lo, hi = np.percentile(residual, [25, 75])
            dynamic = residual > 4*hi-3*lo
            copy = previous.copy()
            copy[dynamic] = frame[dynamic]
            out.append(copy)
            preserved.append(float(dynamic.mean()))
        return np.stack(out), preserved
    return (old if view == "stale" else current), None


def check_inputs(base: dict, processor) -> None:
    """Verify initial RGB, both goal tensors, and both standardized action histories from raw sources."""
    import h5py
    import hdf5plugin  # noqa: F401
    from sklearn.preprocessing import StandardScaler

    t = base["trace"]
    n = base["n_eval"]
    path = HOME/"cache/dev-v2-reacher-400.json"
    training = read(path)["splits"]["train"]
    initial = np.zeros((n, 5, 2), dtype=np.float32)
    goals = []
    with h5py.File(HOME/"datasets/reacher.h5", "r") as f:
        offsets, actions = f["ep_offset"][:], f["action"][:]
        u = actions[np.isin(f["ep_idx"][:], training)]
        scaler = StandardScaler().fit(u[np.isfinite(u).all(1)])
        check(digest(np.stack([scaler.mean_, scaler.scale_])) == t["action_statistics_sha256"],
              "Different standardizer")
        archived = decode(t["camera"][0]["observed"])
        for i, (ep, step) in enumerate(base["starts"]):
            k = int(offsets[ep])+step
            check(np.array_equal(f["pixels"][k], archived[i]), "First frame not from HDF5 start")
            goals.append(f["pixels"][k+25])
            if step:
                count = min(5, step)
                initial[i, -count:] = np.nan_to_num(actions[k-count:k])
    check(t["initial_history_sha256"] == digest(initial), "Different pre-start commands")
    issued = raw.executed(base)
    for j, call in enumerate(t["solver_calls"]):
        slots = call["slots"]
        assignment = np.stack([goals[i] for i in slots])[:, None]
        target = processor._prepare_info({"pixels": assignment})["pixels"]
        check(digest(target) == call["inputs"]["goal"], "Goal pixels differ from the assigned +25 image")
        history = initial if j == 0 else issued[20:25, slots].transpose(1, 0, 2).astype(np.float32)
        expected = scaler.transform(history.reshape(-1, 2)).reshape(len(slots), 1, 10)
        check(digest(expected) == call["inputs"]["action"], "Different standardized past commands")


def independent_map(name: str, train: int, current: np.ndarray) -> np.ndarray:
    """Check row-vector turns by independent column-vector updates in a two-column basis."""
    a, b = map(decode, read(run.calibration.OUTPUT)["encodings"][str(train)])
    ref, live = a.astype(float).mean(0), b.astype(float).mean(0)
    eye = np.eye(a.shape[1])
    forward = reverse = eye
    total = np.zeros_like(eye)
    for x, y in zip(b-live, a-ref, strict=True):
        u = forward @ x
        if min(np.linalg.norm(u), np.linalg.norm(y)) <= 1.e-10:
            continue
        u /= np.linalg.norm(u)
        v = y-u*(u@y)
        if np.linalg.norm(v) <= 1.e-10*np.linalg.norm(y):
            continue
        v /= np.linalg.norm(v)
        plane = np.column_stack((u, v))
        angle = .5*np.arctan2(v@y, u@y)
        c, s = np.cos(angle), np.sin(angle)
        q = eye+plane @ np.array([[c-1, -s], [s, c-1]]) @ plane.T
        forward = q @ forward
        reverse = reverse @ q
        total += 2*np.linalg.solve(q+eye, q-eye)
    summed = (eye+total/2) @ np.linalg.inv(eye-total/2)
    matrix = dict(center=eye, rotation=forward, reverse=reverse, sum=summed)[name]
    return (matrix @ (current-live).T).T + ref


def check_images(rows: dict, preprocessor) -> dict:
    """Match the actual encoder input byte for byte after the official pixel transform."""
    base = rows["direct"]
    check_inputs(base, preprocessor)
    cal = read(run.calibration.OUTPUT)
    a, b = map(decode, cal["images"])
    offset = np.median(a.astype(float)-b, axis=0)
    check(np.array_equal(offset, decode(cal["offset"])), "Wrong spatial calibration")
    stats = {}
    initial = None
    for j, record in enumerate(base["trace"]["camera"]):
        current = decode(record["observed"])
        if j == 0:
            initial = current
        old = initial[record["slots"]]
        cache = {}
        for m, r in rows.items():
            view, path = intervention(m)
            key = view if j and view in ("local", "spatial", "stale") else "raw"
            if key not in cache:
                transformed, preserved = expected_image(key, current, old, offset)
                tensor = preprocessor._prepare_info({"pixels": transformed[:, None].copy()})["pixels"]
                cache[key] = (digest(transformed), digest(tensor))
                if j:
                    stats[key] = dict(absolute_pixel_shift=float(abs(current.astype(float)-transformed).mean()),
                                      retained_new_area=preserved)
            c = r["trace"]["camera"][j]
            check(c["raw"] == digest(current)
                  and (c["final"], r["trace"]["solver_calls"][j]["inputs"]["pixels"]) == cache[key],
                  "Different camera plane or model tensor")
    return stats


def verify_paths(rows: dict) -> dict:
    """Use corrected no-ring forecasts as the factual baseline for each progress gate."""
    base, identity = rows["direct"], rows["identity"]
    n = base["n_eval"]
    live = np.flatnonzero(np.asarray(base["trace"]["live_steps"]) > 25).tolist()
    if not live:
        return {}
    first, now = identity["trace"]["identity_latents"]
    x = unpack(first, n)[live]
    y = unpack(now, len(live))
    checks = {}
    for m in run.ARMS[2:]:
        r = rows[m]
        view, path = intervention(m)
        check(r["adapter"] == asdict(run.CameraConfig(m)), "Different camera version")
        t = r["trace"]
        if not path:
            a, b = t["control_latents"]
            check(a == first, "Changed first latent path")
            v = unpack(b, len(live))
            check(np.array_equal(y[:, 1], v[:, 1]), "Goal encoding changed")
            if view in run.camera.RIGID:
                check(np.array_equal(decode(t["before"]), y[:, 0]), "Different latent input")
                mapping = run.calibration.get(base["train_seed"], view)
                corrected = mapping.apply(y[:, 0]).astype(np.float32)
                expected = independent_map(view, base["train_seed"], y[:, 0])
                check(np.array_equal(corrected, decode(t["after"]))
                      and np.array_equal(corrected, v[:, 0])
                      and np.allclose(corrected, expected, rtol=7.e-8, atol=1.e-9), "Changed calibrated latent")
            checks[m] = dict(mean_squared_shift=float(np.square(v[:, 0]-y[:, 0]).mean()),
                             modified=int(np.any(v[:, 0] != y[:, 0], axis=-1).sum()))
            continue
        key = "identity" if view == "raw" else view
        ref = rows[key]
        target = y if view == "raw" else unpack(ref["trace"]["control_latents"][1], len(live))
        log = t["plans"][1]
        z = np.asarray(log["rotation_trace"])
        cfg = dict(mode=path, harmonic=.75, gain=.5, max_angle=1.05)
        results = [progress.reconstruct(a, b, z[:, :, j], cfg)
                   for j, (a, b) in enumerate(zip(x, target, strict=True))]
        active = [d["admitted"] for d in results]
        check(active == log["admitted"] == log["eligible"] and
              np.allclose(log["rotation_angle"], [d["angle"] for d in results], rtol=0., atol=1.e-5),
              "Different gate or angle")
        progress.branches(ref, r, [s for s, use in zip(live, active, strict=True) if not use])
        checks[m] = dict(admitted=sum(active), error=max(d["error"] for d in results),
                         relative_to_corrected=paired(ref, r))
    for view in ("local", "spatial"):
        if view+"_ring" not in rows:
            continue
        original = np.asarray(rows["raw_ring"]["trace"]["plans"][1]["admitted"], dtype=bool)
        new = np.asarray(rows[view+"_ring"]["trace"]["plans"][1]["admitted"], dtype=bool)
        for alternative in ("_swap", "_sum"):
            if view+alternative in rows:
                check(np.array_equal(new, rows[view+alternative]["trace"]["plans"][1]["admitted"]),
                      "Different eligibility for ordering control")
        strata = {}
        for old, revised in ((False, False), (True, False), (False, True), (True, True)):
            indices = np.asarray(live)[(original == old) & (new == revised)]
            counts = {}
            for policy, baseline in (("raw_ring", "direct"), (view+"_ring", view)):
                row, ref = rows[policy], rows[baseline]
                diff = (np.asarray(row["episode_successes"])-np.asarray(ref["episode_successes"]))[indices]
                a, b = raw.executed(row), raw.executed(ref)
                limit = min(len(a), len(b))
                joint = np.isfinite(a[:limit]) & np.isfinite(b[:limit])
                changed = ((a[:limit] != b[:limit]) & joint).any((0, 2))
                counts[policy] = dict(rescued=int((diff > 0).sum()), harmed=int((diff < 0).sum()),
                                      changed=int(changed[indices].sum()))
            strata[f"{int(old)}{int(revised)}"] = dict(n=len(indices), **counts)
        checks[view+"_eligibility"] = strata
    return checks


def physics(rows: dict) -> dict:
    """Replay the two primitive DMC substeps, checking the first crossing and incoming image."""
    import h5py
    import hdf5plugin  # noqa: F401
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper

    ref = rows["direct"]
    direct = ref["trace"]["camera"]
    live = {s: j for j, s in enumerate(direct[-1]["slots"])} if len(direct) == 2 else {}
    current = decode(direct[-1]["observed"])
    records = {m: [] for m in rows}
    sent = {m: raw.executed(r) for m, r in rows.items()}
    env = ReacherDMControlWrapper(task="qpos_match", seed=11)
    check(env.action_repeat == 2 and env.env.task.qpos_threshold == .05, "Different task")
    try:
        with h5py.File(HOME/"datasets/reacher.h5") as f:
            for i, (ep, t) in enumerate(ref["starts"]):
                offset = int(f["ep_offset"][ep])+t
                q, v, goal = f["qpos"][offset], f["qvel"][offset], f["qpos"][offset+25]
                seen = {}
                for m, row in rows.items():
                    stop = row["trace"]["live_steps"][i]
                    actions = sent[m][:stop, i]
                    key = digest(actions)
                    if key not in seen:
                        env.reset(seed=11+i)
                        env.set_state(q, v)
                        env.set_target_qpos(goal)
                        done = False
                        best, suffix = np.inf, None
                        for j, a in enumerate(actions, 1):
                            check(not done and np.isfinite(a).all(), "Command after early success")
                            for substep in (1, 2):
                                step = env.env.step(a.astype(env.action_spec_dtype))
                                distance = float(np.abs(env.env.physics.data.qpos-goal).max())
                                best = min(distance, best)
                                if j > 25:
                                    suffix = distance if suffix is None else min(suffix, distance)
                                done = bool(distance < .05)
                                check(step.last() == done, "Inconsistent DMC threshold")
                                if done:
                                    break
                            if j == 25 and m == "direct" and i in live:
                                check(np.array_equal(env.render(), current[live[i]]),
                                      "T=25 input does not match simulated commands")
                        seen[key] = dict(success=done, steps=stop, final_repeat=substep, best_error=float(best),
                                         suffix_min_error=suffix, final_error=distance)
                    outcome = seen[key]
                    check(outcome["success"] == bool(row["episode_successes"][i])
                          and outcome["steps"] == stop and (outcome["success"] or stop == 50),
                          "Different first success")
                    records[m].append(outcome)
    finally:
        env.close()
    return records


def contrast(folder: Path) -> dict:
    names = [m for m in run.ARMS if m != "identity"]
    data = load_rows(folder, names)
    results = {}
    for candidate, controls in (("spatial", []), ("local", ["stale", "spatial"]),
                                ("raw_ring", []), ("spatial_ring", ["spatial", "spatial_swap", "spatial_sum"]),
                                ("local_ring", ["local", "local_swap", "local_sum"]),
                                ("rotation", ["center", "reverse", "sum", "spatial"])):
        included = ["direct", candidate, *controls]
        subset = type(data)(data.task, data.train, data.start, data.live, {m: data.success[m] for m in included})
        results[candidate] = analyze(subset, candidate, controls)
    interactions = {}
    for camera in ("local", "spatial"):
        y = data.success
        diff = y[camera+"_ring"]-y[camera]-y["raw_ring"]+y["direct"]
        pair = np.column_stack((y[camera+"_ring"]-y[camera], y["raw_ring"]-y["direct"]))
        _, boot = raw_clusters(data.start, pair, np.random.default_rng(32761), 10000)
        interactions[camera] = dict(total=int(diff.sum()), delta=float(diff.mean()),
                                   conditional_percentiles=np.quantile(boot[:, 0]-boot[:, 1], [.025, .975]).tolist(), by_weight={
            str(s): int(diff[data.train == s].sum()) for s in np.unique(data.train)})
    return dict(contrasts=results, interactions=interactions)


def audit(folder: Path, smoke: bool) -> dict:
    import eval as evaluator
    import stable_worldmodel as swm
    from types import SimpleNamespace

    train = [3072] if smoke else list(raw.TRAIN)
    seed = 32171 if smoke else DRAW
    expected = {f"dev-reacher-s{s}-e{seed}-{m}.json" for s in train for m in run.ARMS}
    check(expected == {p.name for p in folder.glob("*-s*-e*-*.json")}, "Incomplete panel")
    check(Path(evaluator.__file__).resolve() == run.e1.REFERENCE/"eval.py", "Different evaluation")
    transform = evaluator.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))
    preprocessor = swm.policy.BasePolicy(transform={"pixels": transform})
    with patch.object(raw, "source_facts", source_facts if smoke else sources), patch.object(raw, "paired", camera_pair):
        inputs = raw.audit(folder, HOME)
    check(inputs["split"] == "dev" and inputs["tasks"] == ["reacher"] and inputs["train_seeds"] == train
          and inputs["actuator"] == "nominal" and inputs["eval_seeds"] == [seed]
          and inputs["n_eval"] == (12 if smoke else 100), "Unscheduled development records")
    records = {}
    for s in train:
        rows = {m: read(folder/f"dev-reacher-s{s}-e{seed}-{m}.json") for m in run.ARMS}
        records[str(s)] = dict(pixels=check_images(rows, preprocessor), transforms=verify_paths(rows),
                               physics=physics(rows))
        print("Verified", s, seed, flush=True)
    support = [Path(__file__), Path(raw.__file__), Path(progress.__file__),
               ROOT/"analysis/mqr_jepa_intact_outcomes.py", ROOT/"analysis/mqr_jepa_intact_features.py"]
    result = dict(scope="wiring_only" if smoke else "reacher_disjoint_development", inputs=inputs,
                  records=records, audit_sources={p.name: sha256_file(p) for p in support})
    return result if smoke else dict(result, **contrast(folder))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    folder = args.smoke or run.OUTPUT
    file = folder/"camera_control.json"
    data = audit(folder, bool(args.smoke))
    if file.exists() or args.verify:
        check(data == read(file), "Different camera control reconstruction")
    else:
        write_json(file, data)
    for name, study in data.get("contrasts", {}).items():
        for ref, value in study["comparisons"].items():
            print(name, ref, value["overall"], value["training_sign_flip_p_two"])


if __name__ == "__main__":
    main()
