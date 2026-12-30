"""Replay sensor inputs, terminations and paired outcomes of the Reacher GL sensitivity test."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intact_audit as raw
from analysis import mqr_jepa_intact_progress as mechanism
from analysis.mqr_jepa_intact_audit import check, digest, executed, read
from analysis.mqr_jepa_intact_outcomes import Outcomes, analyze, load_rows
from experiments import mqr_jepa_reacher_sensitivity as run
from experiments.mqr_jepa_intact_eval import sha256_file


def replay(rows: dict, processor, env, archive, scaler) -> dict:
    """Recompute every unique actually executed path, with a separate serial GL context."""
    base = rows["direct"]
    t = base["trace"]
    issued = {m: executed(r) for m, r in rows.items()}
    trials, starts, goals, frames = [], [], [], []
    past = np.zeros((base["n_eval"], 5, 2), dtype=np.float32)
    for i, pair in enumerate(base["starts"]):
        ep, step = pair
        k = int(archive["ep_offset"][ep])+step
        starts.append(archive["pixels"][k])
        goals.append(archive["pixels"][k+25])
        if step:
            n = min(step, 5)
            past[i, -n:] = np.nan_to_num(archive["action"][k-n:k])
        seen, outcomes = {}, {}
        target = archive["qpos"][k+25]
        for mode, row in rows.items():
            stop = row["trace"]["live_steps"][i]
            acts = issued[mode][:stop, i]
            token = digest(acts)
            if token not in seen:
                check(run.native.backend.restore(env, archive, pair, 11+i) == k, "Start moved")
                success = False
                closest = np.inf
                for j, a in enumerate(acts, 1):
                    check(not success and np.isfinite(a).all(), "Non-finite or late action")
                    for repeat in (1, 2):
                        step_result = env.env.step(a.astype(env.action_spec_dtype))
                        distance = float(np.abs(env.env.physics.data.qpos-target).max())
                        closest = min(distance, closest)
                        success = distance < .05
                        check(step_result.last() == success, "Reacher criterion changed")
                        if success:
                            break
                    if mode == "direct" and j == 25 and stop > 25:
                        frames.append(env.render())
                seen[token] = dict(success=success, steps=stop, repeat=repeat, min_distance=closest,
                                   final_distance=distance, actions=token)
            out = seen[token]
            check(out["success"] == bool(row["episode_successes"][i]) and out["steps"] == stop
                  and (out["success"] or stop == 50), "Physical trajectory differs")
            outcomes[mode] = out
        trials.append(outcomes)
    check(digest(past) == t["initial_history_sha256"] and
          digest(np.stack([scaler.mean_, scaler.scale_])) == t["action_statistics_sha256"],
          "Different scaler or initial commands")
    for j, plan in enumerate(t["solver_calls"]):
        slots = plan["slots"]
        obs = np.stack(frames if j else starts)[:, None]
        goal = np.stack(goals)[slots, None]
        history = issued["direct"][20:25, slots].transpose(1, 0, 2).astype(np.float32) if j else past
        inputs = {"action": digest(scaler.transform(history.reshape(-1, 2)).reshape(len(slots), 1, 10))}
        for label, rgb in (("pixels", obs), ("goal", goal)):
            inputs[label] = digest(processor._prepare_info({"pixels": rgb})["pixels"])
        check(inputs == plan["inputs"], "Unmatched images, goals or actuated history")
    check(len(frames) == sum(step > 25 for step in t["live_steps"]), "Missing observations")
    return dict(trials=trials, observed_t25=len(frames))


def verify_backend(a: dict, b: dict) -> dict:
    """Check the common prefix and identify real control differences under a changed input."""
    for key in ("starts", "n_eval", "split", "eval_seed", "train_seed", "mode", "checkpoint",
                "evaluation_config", "action_history", "runtime_source_sha256", "physical_gpu_uuid", "sdpa",
                "environment_seeds", "adapter", "versions", "statistics", "task", "actuator", "contract"):
        check(a[key] == b[key], "Changed backend comparison "+key)
    x, y = a["trace"], b["trace"]
    for k in ("initial_history_sha256", "action_statistics_sha256", "module_inputs", "first_plan_executed_sha256"):
        check(x[k] == y[k], "First plan changed "+k)
    l, r = x["solver_calls"], y["solver_calls"]
    check(l[0] == r[0] and len(l) == len(r) and
          np.array_equal(np.minimum(x["live_steps"], 25), np.minimum(y["live_steps"], 25)),
          "Different first solver call or early stop")
    if len(l) > 1:
        check(l[1]["slots"] == r[1]["slots"] and
              all(l[1]["inputs"][k] == r[1]["inputs"][k] for k in ("goal", "action")),
              "Different replanning history")
    u, v = executed(a), executed(b)
    n = min(len(u), len(v))
    live = np.arange(n)[:, None] < np.minimum(x["live_steps"], y["live_steps"])
    diff = (u[:n] != v[:n]).any(-1) & live
    stopped = np.not_equal(x["live_steps"], y["live_steps"])
    result = np.not_equal(a["episode_successes"], b["episode_successes"])
    check(not diff[:25].any() and not ((stopped | result) & ~diff.any(0)).any(),
          "Change without physical intervention")
    return dict(changed=int(diff.any(0).sum()), stop_changes=int(stopped.sum()), outcome_changes=int(result.sum()))


def complete_parent() -> dict:
    """Enforce the embargo by inspecting the planned names before opening any scores."""
    lock = run.panel.selection(run.MESA, run.PARENT)
    expected = run.panel.filenames(run.panel.validate_lock(lock))
    check(set(expected) == {p.name for p in run.MESA.glob("official-*.json")}, "Wait for the full parent panel")
    return lock


def interaction(starts: np.ndarray, train: np.ndarray, direct: np.ndarray, ring: np.ndarray,
                mesa_direct: np.ndarray, mesa_ring: np.ndarray) -> dict:
    """Paired difference of gains. The same episode and all of its weights travel together."""
    n = len(train)
    outcomes = np.stack((direct, ring, mesa_direct, mesa_ring)).astype(int)
    check(outcomes.shape == (4, n) and starts.shape == (n, 2) and n and np.isin(outcomes, [0, 1]).all(),
          "Expected four complete arms")
    gains = outcomes[1]-outcomes[0]-outcomes[3]+outcomes[2]
    seeds, counts = np.unique(train, return_counts=True)
    check(len(seeds) == 3 and len(set(counts)) == 1, "Unbalanced weights")
    per = np.array([gains[train == s].sum() for s in seeds])
    ids, index = np.unique(starts[:, 0], return_inverse=True)
    index = index.ravel()
    size = np.bincount(index)
    values = np.bincount(index, weights=gains)
    rng = np.random.default_rng(54803)
    draws = np.empty(10000)
    for offset in range(0, len(draws), 256):
        idx = rng.integers(len(ids), size=(min(256, len(draws)-offset), len(ids)))
        draws[offset:offset+len(idx)] = values[idx].sum(1)/size[idx].sum(1)
    signs = np.array(list(product((-1, 1), repeat=3)))
    return dict(count=int(gains.sum()), delta=float(gains.mean()), sources=len(ids),
                net_by_weight={str(s): int(v) for s, v in zip(seeds, per)},
                conditional_percentiles=np.quantile(draws, [.025, .975]).tolist(),
                training_sign_flip_p_two=float((abs(signs@per) >= abs(per.sum())).mean()))


def paired_reference(folder: Path, design: dict) -> dict:
    """Only compare against the registered parent once its entire inventory exists."""
    lock = complete_parent()
    paired = {}
    for name, key in run.names(design).items():
        run.panel.bind_cell(run.MESA, name, run.PARENT)
        parent = read(run.MESA/name)
        run.panel.validate_row(lock, parent, key)
        if key[-1] != "direct":
            run.panel.validate_pair(read(run.MESA/(name.rsplit("-", 1)[0]+"-direct.json")), parent)
        paired[name] = dict(parent=sha256_file(run.MESA/name), **verify_backend(parent, read(folder/name)))
    methods = ["direct", design["candidate"]]
    ref = load_rows(folder, methods)
    mesa = load_rows(run.MESA, methods)
    mask = mesa.task == "reacher"
    check(all(np.array_equal(getattr(ref, k), getattr(mesa, k)[mask]) for k in ("start", "task", "train", "live")),
          "Wrong source pairing across renderers")
    table = Outcomes(ref.task, ref.train, ref.start, ref.live,
                     {"direct": mesa.success["direct"][mask], "nvidia": ref.success["direct"]})
    k = design["candidate"]
    effect = interaction(ref.start, ref.train, ref.success["direct"], ref.success[k],
                         mesa.success["direct"][mask], mesa.success[k][mask])
    return dict(rows=paired, contrast=analyze(table, "nvidia", []), interaction=effect)


def audit(folder: Path, key: str, smoke: bool) -> dict:
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    import stable_worldmodel as swm
    from sklearn.preprocessing import StandardScaler
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper

    lock = run.locked(folder, key, smoke)
    if not smoke:
        complete_parent()
    d = lock["design"]
    check(set(run.names(d)) == {p.name for p in folder.glob("*-s*-e*-*.json")}
          == {p.name for p in (folder/"requests").glob("*.json")}, "Incomplete comparison")
    check(Path(evaluator.__file__).resolve() == run.e1.REFERENCE/"eval.py", "Unexpected evaluation code")
    inputs = raw.audit(folder, run.HOME)
    transform = evaluator.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))
    processor = swm.policy.BasePolicy(transform={"pixels": transform})
    records = {}
    env = ReacherDMControlWrapper(task="qpos_match", seed=11)
    try:
        env.reset(seed=11)
        env.render()
        expected = read(run.native.backend.output("nvidia"))
        check(env.action_repeat == 2 and env.env.task.qpos_threshold == .05
              and run.native.backend.graphics(env, "nvidia") == expected["gl"]
              and run.native.backend.fingerprint(env) == expected["facts"]["model"], "Different replay system")
        with h5py.File(run.HOME/"datasets/reacher.h5", "r") as f:
            u = f["action"][:]
            if smoke:
                eligible = read(run.HOME/"cache/dev-v2-reacher-400.json")["splits"]["train"]
                u = u[np.isin(f["ep_idx"][:], eligible)]
            scaler = StandardScaler().fit(u[np.isfinite(u).all(1)])
            for seed in d["train_seeds"]:
                for draw in d["eval_seeds"]:
                    prefix = f"{d['split']}-reacher-s{seed}-e{draw}"
                    rows = {m: run.validate(folder, key, lock, prefix+"-"+m+".json") for m in d["modes"]}
                    records[prefix] = dict(mechanism=mechanism.cell(rows, run.HOME),
                                           physics=replay(rows, processor, env, f, scaler))
                    print("REPLAY", seed, draw, flush=True)
    finally:
        env.close()
    stat = analyze(load_rows(folder, [k for k in d["modes"] if k != "identity"]), d["candidate"], d["controls"])
    return dict(selection=key, inputs=inputs, records=records, within=stat,
                between=None if smoke else paired_reference(folder, d))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection")
    p.add_argument("--pilot", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    folder = args.pilot.resolve() if args.pilot else run.DEST
    smoke = args.pilot is not None
    if smoke:
        check(run.HOME/"cache" in folder.parents, "Expected wiring folder")
    key = sha256_file(folder/"design.json") if smoke else args.selection
    result = audit(folder, key, smoke)
    path = folder/"paired.json"
    if path.exists() or args.verify:
        check(read(path) == result, "Different replay outcomes")
    else:
        run.panel.create(path, result)
    print("Within", result["within"]["comparisons"]["direct"]["overall"])
    if not smoke:
        print("Between", result["between"]["contrast"]["comparisons"]["direct"]["overall"])


if __name__ == "__main__":
    main()
