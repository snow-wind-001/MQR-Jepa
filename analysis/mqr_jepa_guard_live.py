"""Independent source, action, physics and registration audit for the live forecast guard."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_block_control as block
from analysis import mqr_jepa_intact_audit as raw
from analysis import mqr_jepa_intact_progress as progress
from analysis import mqr_jepa_reacher_sensitivity as sensor
from analysis.mqr_jepa_intact_audit import check, digest, executed, read
from analysis.mqr_jepa_intact_features import unpack
from analysis.mqr_jepa_intact_outcomes import analyze, load_rows
from analysis.mqr_jepa_intact_recovery import initial_states
from experiments import mqr_jepa_guard_live as run
from experiments.mqr_jepa_intact_eval import sha256_file


def assignments(f, task: str, pilot: bool, draws: list) -> tuple[dict, object]:
    """Rebuild disjoint source sets and first histories independently of the evaluator."""
    from sklearn.preprocessing import StandardScaler

    home = run.HOME
    lengths = f["ep_len"][:].ravel().astype(np.int64)
    offsets = f["ep_offset"][:].ravel().astype(np.int64)
    ids = f["episode_idx" if "episode_idx" in f else "ep_idx"][:].ravel().astype(np.int64)
    steps = f["step_idx"][:].ravel().astype(np.int64)
    u = f["action"][:]
    path = home/"cache"/run.SOURCE[task]
    spec = read(path)
    if pilot:
        before = "progress-pusht-32303.json" if task == "pusht" else "reacher-views-34031.json"
        paths = [home/"cache"/before]
        splits = [read(paths[0])["splits"]]
    else:
        old = {e for d in raw.EVAL for e, _ in raw.starts_from_rows(ids, steps, d)}
        for public in (home/"CLEAR-LeWM/manifests/v0.8"/task).glob("*-n100.json"):
            old.update(pair["episode_id"] for pair in read(public)["pairs"])
        old.update(read(home/f"cache/dev-v2-{task}-400.json")["splits"]["test"])
        if task == "pusht":
            for prefix in ("progress", "temporal", "live-blocks", "guarded-prefix"):
                previous = list((home/"cache").glob(prefix+"-pusht-*.json"))
                check(len(previous) == 6, "Missing old development exclusion")
                for file in previous:
                    old.update(read(file)["splits"]["test"])
        available = sorted(set(spec["splits"]["train"])-old)
        usable = [e for e in available if lengths[e] > 25]
        seed = 51403 if task == "pusht" else 51407
        total = 600 if task == "pusht" else 300
        chosen = np.random.default_rng(seed).choice(usable, total, replace=False).tolist()
        check(len(set(chosen)) == total and not set(chosen).intersection(old), "Repeated or leaked trajectory")
        wiring = {p["episode_id"] for file in (home/"cache").glob(f"clear-smoke-{task}-*/diagnostic.json")
                  for p in read(file)["pairs"]}
        check(len(wiring) == (16 if task == "pusht" else 8) and not wiring.intersection(chosen),
              "Changed or leaked CLEAR wiring cohort")
        train = sorted(set(available)-set(chosen)-wiring)
        splits = []
        paths = []
        for j, draw in enumerate(draws):
            test = sorted(chosen[j*100:j*100+100])
            paths.append(home/"cache"/f"guard-v2-{task}-{draw}.json")
            split = dict(train=train, test=test, val=sorted(set(range(len(lengths)))-set(test)-set(train)))
            check(read(paths[-1]) == dict(spec, seed=seed, splits=split), "Changed action-scaling split")
            splits.append(split)
    data = u[np.isin(ids, splits[0]["train"])]
    scaler = StandardScaler().fit(data[np.isfinite(data).all(1)])
    facts = {}
    for seed, manifest, split in zip(draws, paths, splits, strict=True):
        starts = raw.dev_starts(split["test"], lengths, 100, seed)
        history = np.zeros((100, 5, 2), dtype=np.float32)
        for i, (e, k) in enumerate(starts):
            p = int(offsets[e])+k
            if k:
                m = min(5, k)
                history[i, -m:] = np.nan_to_num(u[p-m:p])
        facts[seed] = dict(starts=starts, initial_history_sha256=digest(history),
                           action_statistics_sha256=digest(np.stack([scaler.mean_, scaler.scale_])),
                           manifest_sha256=sha256_file(manifest))
    return facts, scaler


def decisions(path: np.ndarray, second: np.ndarray, record: np.ndarray, mode: str) -> dict:
    """Rebuild a selected post-observation intent and rotated one-step forecasts in float64."""
    z, target, p, q = path[0], second[1], path[-1], second[0]
    check(np.allclose(path[1], target, atol=1.e-4, rtol=1.e-4) and record.shape == (5, 4, len(q))
          and np.isfinite(record).all(), "Incomplete causal trace")
    norm = np.linalg.norm
    eligible = bool(norm(target-z) > 1.e-6 and norm(q-target) > .8*norm(target-z))
    proxy = z if mode == "guard_static" else p
    evidence = bool((proxy-.5*(q+target))@(q-target) > 0.)
    applied = eligible and (mode == "progress_ring" or evidence)
    estimate = p+q-target if mode == "guard_goal_error" else q
    variant = mode.replace("guard_", "progress_") if mode in run.guard.MODES else "progress_ring"
    theta, u, v = progress.plane(path, estimate, dict(mode=variant, harmonic=.75, max_angle=1.05, gain=.5))
    if not applied:
        check(np.array_equal(record[:, 2], second[2:]), "Closed branch altered the original predictor")
        theta = 0.
    error = 0.
    state = q
    for before, after, prediction, rotated in record:
        a = target-state
        expected = np.stack((a, progress.turn(a, -theta, u, v),
                             state+progress.turn(prediction-state, theta, u, v)))
        actual = np.stack((before, after, rotated))
        check(np.allclose(actual, expected, atol=1.e-5, rtol=2.e-5), "Different intent or recurrent prediction")
        if not applied:
            check(np.array_equal(before, after) and np.array_equal(prediction, rotated), "Rejected update changed state")
        error = max(error, float(np.max(np.abs(expected-actual))))
        state = rotated
    return dict(eligible=eligible, supported=evidence, admitted=applied, angle=float(theta), max_error=error)


def mechanism(rows: dict) -> dict:
    base = rows["direct"]
    t = rows["identity"]["trace"]
    initial = unpack(t["identity_latents"][0], base["n_eval"])
    slots = [i for i, length in enumerate(t["live_steps"]) if length > 25]
    if slots:
        second = unpack(t["identity_latents"][1], len(slots))
    outcomes = np.array(base["episode_successes"])
    results = {}
    for mode in run.ARMS[2:]:
        item = rows[mode]
        facts = raw.paired(base, item)
        logs = item["trace"]["plans"]
        check(not set(logs[0]).intersection({"supported", "eligible", "rotation_trace", "admitted"}),
              "Intervention before feedback")
        active, error = [], 0.
        if slots:
            plan = logs[1]
            check(plan["slots"] == slots, "Changed replan order")
            rotations = np.array(plan["rotation_trace"])
            check(rotations.shape == (5, 4, len(slots), 192), "Wrong trace dimensions")
            replay = [decisions(initial[i], second[j], rotations[:, :, j], mode) for j, i in enumerate(slots)]
            for k in ("eligible", "admitted", "supported"):
                if mode != "progress_ring" or k != "supported":
                    check([r[k] for r in replay] == plan[k], "Inconsistent "+k)
            if mode not in ("guard_endpoint", "guard_sum"):
                check(plan["max_path_norm2_error"] <= 1.e-5, "Path norm changed")
            check(np.allclose(plan["rotation_angle"], [r["angle"] for r in replay], rtol=0., atol=1.e-5),
                  "Wrong plane rotation")
            check(sum(int(r["angle"] > 1.e-6) for r in replay) == facts["nonzero_updates"],
                  "Incorrect active count")
            error = max(r["max_error"] for r in replay)
            active = [s for s, r in zip(slots, replay) if r["admitted"]]
            progress.branches(base, item, sorted(set(slots)-set(active)))
            if mode in ("guard_ring", "guard_static"):
                progress.branches(rows["progress_ring"], item, active)
        delta = np.array(item["episode_successes"])-outcomes
        changed = np.flatnonzero(delta)
        check(set(changed) <= set(active), "Unexplained success gain or loss")
        def difference(slot):
            return dict(slot=int(slot), source=base["starts"][slot], delta=int(delta[slot]))
        results[mode] = dict(counts=facts, active=active, max_error=error,
                             storage_per_slot=logs[0]["forecast_bytes"]/base["n_eval"],
                             failed_admitted=int((outcomes[active] == 0).sum()),
                             interventions=[difference(i) for i in changed], exposure=block.exposure(base, item))
    common = results["guard_ring"]["active"]
    check(all(results[k]["active"] == common for k in (*run.guard.MODES, "guard_goal_error")),
          "Unequal selection in the matched controls")
    return results


def gate_strata(rows: dict, effects: dict) -> dict:
    """Separate rejection of harmful actions from active rescues, paired by start."""
    ref = rows["direct"]
    modes = ("progress_ring", "guard_static", "guard_ring", "guard_goal_error")
    live = {i for i, t in enumerate(ref["trace"]["live_steps"]) if t > 25}
    predicted = set(effects["guard_ring"]["active"])
    static = set(effects["guard_static"]["active"])
    allowed = set(effects["progress_ring"]["active"])
    check(predicted | static <= allowed <= live, "Inconsistent admission")
    buckets = dict(both=predicted & static, forecast_only=predicted-static, static_only=static-predicted,
                   neither=live-(predicted | static))
    outcome = np.array(ref["episode_successes"], dtype=np.int8)
    a = executed(ref)
    result = {}
    for key, ids in buckets.items():
        subset = sorted(ids)
        stats = {"n": len(ids), "eligible": len(ids & allowed), "direct": int(outcome[subset].sum())}
        for mode in modes:
            row = rows[mode]
            b = executed(row)
            t = min(len(a), len(b))
            joint = np.isfinite(a[:t]).all(-1) & np.isfinite(b[:t]).all(-1)
            changed = (joint & (a[:t] != b[:t]).any(-1)).any(0)[subset]
            delta = (np.asarray(row["episode_successes"], dtype=np.int8)-outcome)[subset]
            check(not ((delta != 0) & ~changed).any(), "Outcome changed without a new command")
            stats[mode] = dict(changed=int(changed.sum()), rescued=int((delta > 0).sum()),
                               harmed=int((delta < 0).sum()))
        result[key] = stats
    check(sum(group["n"] for group in result.values()) == len(live), "Nonexclusive gate strata")
    for mode in modes:
        for k, count in (("rescued", "rescued"), ("harmed", "harmed"), ("changed", "changed_executed")):
            check(sum(g[mode][k] for g in result.values()) == effects[mode]["counts"][count],
                  "Inconsistent gate stratum "+k)
    return result


def push_inputs(ref: dict, init: list, archive, scaler, processor) -> int:
    """Reconstruct both upstream calls from archive images and the commands actually sent."""
    from stable_worldmodel.envs.pusht.env import PushT

    t = ref["trace"]
    sent = executed(ref)
    initial = np.zeros((ref["n_eval"], 5, 2), dtype=np.float32)
    frames, goals, starts = [], [], []
    for i, (episode, step) in enumerate(ref["starts"]):
        k = int(archive["ep_offset"][episode])+step
        starts.append(archive["pixels"][k])
        goals.append(archive["pixels"][k+25])
        if step:
            n = min(step, 5)
            initial[i, -n:] = np.nan_to_num(archive["action"][k-n:k])
        if t["live_steps"][i] <= 25:
            continue
        env = PushT()
        try:
            env.reset(seed=ref["eval_seed"]+i)
            env._set_state(init[i][0])
            env._set_goal_state(init[i][1])
            for action in sent[:25, i]:
                _, _, done, truncated, _ = env.step(action)
                check(not done and not truncated, "Stopped before the second image")
            frames.append(env.render().copy())
        finally:
            env.close()
    check(digest(initial) == t["initial_history_sha256"] and
          digest(np.stack([scaler.mean_, scaler.scale_])) == t["action_statistics_sha256"],
          "Initial actions or scaling differ")
    for j, plan in enumerate(t["solver_calls"]):
        indices = plan["slots"]
        previous = sent[20:25, indices].transpose(1, 0, 2).astype(np.float32) if j else initial
        values = {"action": digest(scaler.transform(previous.reshape(-1, 2)).reshape(len(indices), 1, 10))}
        for label, pixels in (("pixels", np.stack(frames if j else starts)), ("goal", np.stack(goals)[indices])):
            values[label] = digest(processor._prepare_info({"pixels": pixels[:, None]})["pixels"])
        check(values == plan["inputs"], "Changed PushT image or history at plan "+str(j))
    return len(frames)


def physical(rows: dict, archive, scaler, processor) -> dict:
    """Reproduce every distinct executed PushT path through first success."""
    base = rows["direct"]
    init = initial_states(base, run.HOME)
    sent = {mode: executed(r) for mode, r in rows.items()}
    count = 0
    for i, state in enumerate(init):
        plans = []
        for k, r in rows.items():
            stop = r["trace"]["live_steps"][i]
            plans.append((r["episode_successes"][i], stop, sent[k][:stop, i]))
        count += block.replay((state, base["eval_seed"]+i, plans))
    return dict(unique_executions=count, observed_t25=push_inputs(base, init, archive, scaler, processor))


def audit(folder: Path, task: str, key: str, pilot: bool) -> dict:
    import h5py
    import hdf5plugin  # noqa: F401

    lock = run.panel.selection(folder, key)
    d = lock["design"]
    manifests, deps = run.prepare(task, pilot)
    check(d == run.design(task, pilot, manifests, deps), "Design changed")
    files = {run.name(task, *item) for item in product(d["weights"], d["draws"], d["arms"])}
    check(files == {x.name for x in folder.glob("dev-*.json")} == {x.name for x in (folder/"requests").glob("*.json")},
          "Incomplete paired cohort")
    check(all(read(folder/"requests"/f)["requested_ns"] > lock["created_ns"] for f in files),
          "Late registration")
    records = {}
    with ExitStack() as ctx:
        f = ctx.enter_context(h5py.File(run.HOME/"datasets"/(raw.TASKS[task]+".h5"), "r"))
        facts, scaler = assignments(f, task, pilot, d["draws"])
        with patch.object(raw, "source_facts", return_value=facts):
            inputs = raw.audit(folder, run.HOME)
        import eval as evaluator
        import stable_worldmodel as swm
        transform = evaluator.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))
        processor = swm.policy.BasePolicy(transform={"pixels": transform})
        if task == "reacher":
            from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper

            run.native.backend.nvidia_card()
            env = ReacherDMControlWrapper(task="qpos_match", seed=11)
            ctx.callback(env.close)
            env.reset(seed=11)
            env.render()
            check(run.native.backend.graphics(env, "nvidia") == read(run.native.backend.output("nvidia"))["gl"],
                  "Different backend at audit")
        for w, draw in product(d["weights"], d["draws"]):
            rows = {m: run.validate(folder, key, d, w, draw, m) for m in d["arms"]}
            if pilot:
                root = run.OUT/"pusht-progress-six" if task == "pusht" else run.native.DEV
                for m, other in (("direct", "direct"), ("progress_ring", "progress_ring" if task == "pusht" else "raw_ring")):
                    actual, old = rows[m], read(root/run.name(task, w, draw, other))
                    check(actual["starts"] == old["starts"] and actual["episode_successes"] == old["episode_successes"]
                          and actual["trace"]["solver_calls"] == old["trace"]["solver_calls"]
                          and actual["trace"]["all_actions_sha256"] == old["trace"]["all_actions_sha256"]
                          and actual["trace"]["live_steps"] == old["trace"]["live_steps"],
                          "Known validation trajectories changed")
            effects = mechanism(rows)
            check_inputs = (physical(rows, f, scaler, processor) if task == "pusht" else
                            sensor.replay(rows, processor, env, f, scaler))
            check(check_inputs["observed_t25"] == effects[d["primary"]]["counts"]["replanned"],
                  "Missing t25 images")
            records[f"{w}_{draw}"] = dict(effects=effects, physical=check_inputs, strata=gate_strata(rows, effects))
            print("Guard verified", task, w, draw, flush=True)
    names = [k for k in d["arms"] if k != "identity"]
    test = analyze(load_rows(folder, names), d["primary"], [m for m in names if m not in ("direct", d["primary"])])
    return dict(scope="wiring" if pilot else "independent_development", selection=key, inputs=inputs, records=records,
                primary=test)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=tuple(run.POOL))
    p.add_argument("--pilot", type=Path)
    p.add_argument("--selection")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    dest = run.directory(args.task, args.pilot)
    selection = sha256_file(dest/"design.json") if args.pilot else args.selection
    data = audit(dest, args.task, selection, args.pilot is not None)
    path = dest/"verified.json"
    if path.exists() or args.verify:
        check(read(path) == data, "Different guard audit")
    else:
        run.panel.create(path, data)
    for trial, value in data["primary"]["comparisons"].items():
        print("Difference against", trial, value["overall"])
