"""Fixed-duration counterfactual rule checks and an expanded shortcut diagnostic for PushCube."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.mqr_jepa_outcome_validation import DEFAULT, load_run, paired
from experiments import mqr_jepa_outcome_control as study
from mqr.jepa import continual_stream_v4 as stream
from mqr.jepa import push_controller
from mqr.jepa.push_dynamics import ContactServo
from mqr.jepa.push_value import PushValueAgent, ValueConfig


def fixed_push(env: stream.ContinualRobotEnvWrapper, ep: stream.StreamEpisodeV4,
               servo: ContactServo, *, mirror: bool) -> dict:
    """Never stop early. Hide every success bit until the rollout has finished."""
    obs, mem = study.reset(env, ep, mirror=mirror)
    digest = sha256(obs.tobytes())
    reached = False
    for _ in range(env.max_steps):
        action = servo.action(obs)
        nxt, info = env.step_physics(action, mem_4d=mem)
        servo.observe(obs, action, nxt, contact=info["pusher_cube_contact"], wall=info["contact_violation"])
        reached |= bool(info["reached"])
        digest.update(action.tobytes())
        digest.update(nxt.tobytes())
        obs = nxt
    return dict(success=bool(reached and not servo.wall), wall=servo.wall, delivered=servo.delivered,
                steps=env.max_steps, trajectory=digest.hexdigest())


@torch.no_grad()
def paired_rules(seed: int, model, demos: list, episodes: list) -> dict:
    """Two independent learners see the same neutral histories with opposite hidden rewards."""
    env = stream.ContinualRobotEnvWrapper(max_steps=65)
    pairs = {}
    sham = np.random.default_rng(seed * 1009 + 310).integers(0, 2, len(episodes))
    for condition in ("actual", "none", "sham"):
        runs = []
        cfg = ValueConfig(growth="none", reward_updates=condition != "none", seed=seed)
        for invert in (False, True):
            policy = PushValueAgent(model, demos, cfg)
            rows = []
            for i, ep in enumerate(episodes):
                history = policy.encode(ep.obs_seq, ep.hist_actions, ep.goal_obs)
                decision = policy.decide(history)
                servo = policy.servo(decision)
                record = fixed_push(env, ep, servo, mirror=invert)
                feedback = record["success"] if condition == "actual" else bool(condition == "sham" and sham[i])
                policy.finish(decision, servo, success=feedback)
                record.update(index=i, phase=ep.phase_name, key=history.key.hex(), side=decision.side,
                              supplied=feedback, confidence=abs(decision.score))
                rows.append(record)
            runs.append(rows)
        for i, (left, right) in enumerate(zip(*runs, strict=True)):
            if left["key"] != right["key"]:
                raise RuntimeError("Mismatched causal inputs")
            if condition != "actual" or i == 0 or left["side"] == right["side"]:
                if left["trajectory"] != right["trajectory"]:
                    raise RuntimeError("Hidden rule changed the motion or pre-feedback choice")
        pairs[condition] = runs
    return pairs


def wider_gate(seed: int, training: list) -> dict:
    """Supplementary assessment of sampling variation. The original audit is unchanged."""
    cfg = stream.ContinualStreamConfig(episodes_per_phase=128)
    data = stream.build_continual_stream_v4(
        seed=seed * 1009 + 307, cfg=cfg, train_episodes_for_overlap_check=training)
    return dict(seed=data.seed, integrity=data.integrity,
                **stream.verify_stream_antishortcut_gate(data.episodes, max_shortcut_acc=.55))


def independent_noise(seed: int, model, demos: list, episodes: list) -> list[dict]:
    """Resample only navigation noise. Reuse the public staging data and motor commands."""
    rng = np.random.default_rng(seed * 1009 + 311)
    env = stream.ContinualRobotEnvWrapper()
    policies = {key: push_controller.OutcomePushController(model, demos, ValueConfig(seed=seed),
                                                            filter_unreliable=key == "filtered")
                for key in ("raw", "filtered")}
    rows = []
    for ep in episodes:
        noise = int(rng.integers(2**32, 2**48))
        if noise == ep.noise_seed:
            raise RuntimeError("Expected an independent navigation seed")
        row = dict(index=ep.episode_idx, seed=noise)
        for key, policy in policies.items():
            obs, mem = study.reset(env, replace(ep, noise_seed=noise))
            policy.reset_episode(ep.goal_obs, pre_obs_seq=ep.obs_seq, pre_act_seq=ep.hist_actions)
            if policy.agent.context != -1:
                raise RuntimeError("This check assumes that noise episodes cannot write to a rule")
            previous, wall, states, actions = ep.prev_action, False, [obs], []
            for i in range(env.max_steps):
                a = policy.act(obs, i, previous)
                nxt, info = env.step_physics(a, mem_4d=mem)
                policy.observe_transition(obs, a, nxt, info)
                obs, previous = nxt, a
                states.append(obs)
                actions.append(a)
                wall |= bool(info["contact_violation"])
                if info["reached"] and not wall:
                    break
            success = bool(info["reached"] and not wall)
            policy.observe_episode_end(np.stack(states[:-1]), np.stack(actions), np.stack(states[1:]),
                                       success=success)
            row[key] = dict(success=success, wall=wall, steps=len(actions),
                            actions_sha256=sha256(np.stack(actions).tobytes()).hexdigest())
        rows.append(row)
    return rows


def live_control(seed: int, n: int, model, demos: list, training: list, reference: dict) -> dict:
    """Verify the live adapter through v4, without the target expert."""
    data = study.make_stream(seed, n, training, "standard")
    hashes = []

    class Recorded(push_controller.OutcomePushController):
        def observe_episode_end(self, obs_traj, act_traj, next_obs_traj, *, success, **kwargs):
            hashes.append(sha256(act_traj.tobytes()).hexdigest())
            return super().observe_episode_end(obs_traj, act_traj, next_obs_traj, success=success, **kwargs)

    agent = Recorded(model, demos, ValueConfig(seed=seed))
    frozen = reference["frozen"]
    old = [row for row in frozen if row["phase"] == "A_revisit"]
    transfer = [row for row in frozen if row["phase"] == "E"]
    cache = dict(A_revisit={"success_rate": np.mean([r["success"] for r in old])},
                 E={"success_rate": np.mean([r["success"] for r in transfer]),
                    "first_half_success": np.mean([r["success"] for r in transfer[:n//2]])},
                 non_noise_success=np.mean([r["success"] for r in frozen if r["phase"] != "N"]))
    score = stream.run_continual_stream_v4(data, agent, model, provide_feedback=False,
                                           base_reference_cache=cache, seed=seed)
    if score.cumulative_feedback or score.cumulative_feedback_steps:
        raise RuntimeError("Unexpected target expert feedback")
    rows = []
    for h, actual, normal, direct in zip(hashes, score.episode_trace, reference["full"], frozen, strict=True):
        filtered = actual["last_operation"] == "filtered"
        same = (h == normal["actions_sha256"] and actual["success"] == normal["success"]
                and actual["collided"] == normal["wall"])
        if (filtered == normal["flow_ok"] or (not filtered and not same)
                or actual["phase_name"] != normal["phase"] or actual["phase_name"] != direct["phase"]):
            raise RuntimeError(f"Live policy mismatch for seed {seed} episode {actual['episode_idx']}")
        rows.append(dict(phase=actual["phase_name"], index=actual["episode_idx"], success=actual["success"],
                         filtered=filtered, same=same, wall=actual["collided"], actions_sha256=h,
                         direct=direct["success"], direct_wall=direct["wall"],
                         gain=int(actual["success"]) - int(normal["success"])))
    return dict(rows=rows, nominal_action_max_diff=score.nominal_action_max_diff_all_steps,
                independent=independent_noise(seed, model, demos, data.phase_slices()["N"]),
                expert_steps=score.cumulative_feedback_steps)


def evaluate(seed: int, cache: Path, verification: dict) -> dict:
    study.check_seeds([seed])
    torch.set_num_threads(1)
    training = study.source_stream(seed)
    demos = study.source_view(training)
    model, meta = study.load_source(seed, cache, "cuda:0", demos)
    data = study.make_stream(seed, 16, training, "matched")
    episodes = [ep for ep in data.episodes if ep.phase_name in ("A", "B", "A2", "B2")]
    result = paired_rules(seed, model, demos, episodes)
    gate = wider_gate(seed, training)
    live = {n: live_control(seed, n, model, demos, training, control) for n, control in verification.items()}
    print("[fixed-duration pairs]", seed, len(episodes), "expanded audit", gate["antishortcut_passed"], flush=True)
    return dict(seed=seed, model=meta["state_file_sha256"], pairs=result, wider=gate, live=live)


def summarize(results: list[dict]) -> dict:
    conditions = results[0]["pairs"].keys()
    scores = {}
    for name in conditions:
        items = [rec["pairs"][name] for rec in results]
        pairs = [(left, right) for runs in items for left, right in zip(*runs, strict=True)]
        scores[name] = dict(n=len(pairs), both=sum(left["success"] and right["success"] for left, right in pairs),
                            success=sum(int(left["success"]) + int(right["success"]) for left, right in pairs),
                            opposite=sum(left["side"] != right["side"] for left, right in pairs),
                            identical=sum(left["trajectory"] == right["trajectory"] for left, right in pairs),
                            wall=sum(int(left["wall"]) + int(right["wall"]) for left, right in pairs),
                            per_seed=[float(np.mean([left["success"] and right["success"] for left, right in zip(*runs)]))
                                      for runs in items])
        scores[name]["phases"] = {}
        for p in ("A", "B", "A2", "B2"):
            rows = [(left, right) for left, right in pairs if left["phase"] == p]
            scores[name]["phases"][p] = dict(n=len(rows), both=sum(left["success"] and right["success"] for left, right in rows),
                                              original=sum(left["success"] for left, _ in rows),
                                              inverted=sum(right["success"] for _, right in rows))
    live = {}
    for n in results[0]["live"]:
        rows = [row for r in results for row in r["live"][n]["rows"]]
        noisy = [row for row in rows if row["phase"] == "N"]
        independent = [row for r in results for row in r["live"][n]["independent"]]
        live[n] = dict(n=len(rows), noise=len(noisy), noise_success=sum(r["success"] for r in noisy),
                       gain=sum(r["gain"] for r in rows), filtered=sum(r["filtered"] for r in rows),
                       direct=sum(r["direct"] for r in noisy), direct_wall=sum(r["direct_wall"] for r in noisy),
                       outside_noise=sum(r["filtered"] for r in rows if r["phase"] != "N"),
                       same_unfiltered=sum(r["same"] for r in rows if not r["filtered"]),
                       independent={k: {metric: sum(row[k][metric] for row in independent)
                                        for metric in ("success", "wall")} for k in ("raw", "filtered")},
                       collisions=sum(r["wall"] for r in rows),
                       nominal_max=max(r["live"][n]["nominal_action_max_diff"] for r in results))
    return dict(scores=scores, live=live, wider_passed=sum(r["wider"]["antishortcut_passed"] for r in results),
                actual_vs_sham=paired(scores["actual"]["per_seed"], scores["sham"]["per_seed"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--directory", type=Path, default=DEFAULT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    plan = json.loads((args.directory / "protocol.json").read_text())
    if study._file_hashes() != plan["files"] or tuple(plan["seeds"]) != study.REPLICATION:
        raise RuntimeError("Unmatched study definition")
    verification = {seed: {} for seed in plan["seeds"]}
    for name in ("short", "long"):
        raw = load_run(args.directory / f"replication_{name}.json.gz", plan, name)
        for record in raw["records"]:
            verification[record["seed"]][raw["episodes_per_phase"]] = {
                arm: [{k: row[k] for k in ("phase", "success", "wall", "actions_sha256", "flow_ok") if k in row}
                      for row in record["arms"][arm]["rows"]] for arm in ("full", "frozen")}
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(evaluate, seed, args.cache_dir, verification[seed]) for seed in plan["seeds"]]
        results = [f.result() for f in futures]
    scores = summarize(results)
    primary = json.loads((args.directory / "replication_summary.json").read_text())
    for rec, expected in zip(results, primary["summaries"]["matched"]["seeds"], strict=True):
        if rec["seed"] != expected["seed"] or rec["model"] != expected["cache"]:
            raise RuntimeError("Mismatched learner")
    study.save_result(args.directory / "fixed_pairs.json.gz", dict(
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        controller_sha256=sha256(Path(push_controller.__file__).read_bytes()).hexdigest(), records=results))
    (args.directory / "fixed_pairs_summary.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(scores)


if __name__ == "__main__":
    main()
