"""Mirror every rule in a nominal motor stream, including event learning and reversal.

The binary rewards are complements for delivered options. No phase, label,
distance, expert, time-to-termination or counterfactual is supplied to a policy.
"""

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

from analysis.mqr_jepa_outcome_audit import fixed_push
from analysis.mqr_jepa_outcome_validation import DEFAULT, holm, paired
from experiments import mqr_jepa_outcome_control as study
from experiments.mqr_jepa_outcome_actuation import CONFIRMATION
from mqr.jepa import continual_stream_v4 as stream
from mqr.jepa.push_value import PushValueAgent


ARMS = ("full", "no_growth", "no_reward", "sum")
EVENTS = ("D", "D_revisit", "E_rule")


def _episodes(seed: int, training: list) -> stream.ContinualStreamV4:
    """Vary lengths, withhold boundaries and present D's opposite under nominal motors."""
    rng = np.random.default_rng(seed * 1009 + 435)
    specs = [("A", "nominal"), ("B", "rule_b_existing_mem"), ("A2", "nominal"),
             ("B2", "rule_b_existing_mem"), ("D", "collision_d"), ("A3", "nominal"),
             ("D_revisit", "collision_d"), ("E_rule", "collision_d")]
    # For E_rule the evaluator mirrors D's target after staging. Generate
    # nominal starts so that E's usual motor bias cannot identify a switch.
    phases = [stream.StreamPhaseSpec(name, int(rng.integers(13, 20)), decision_rule=rule)
              for name, rule in specs]
    data = stream.build_continual_stream_v4(
        seed * 1009 + 437, cfg=stream.ContinualStreamConfig(episodes_per_phase=16),
        phases=phases, train_episodes_for_overlap_check=training)
    if (not data.integrity["integrity_passed"] or data.integrity["exact_overlap"]
            or any(ep.physics_shift != "nominal" for ep in data.episodes)):
        raise RuntimeError("Unexpected physical shift or overlap")
    return data


def _roll(seed: int, base, demos: list, episodes: list, arm: str, mirrored: bool) -> list[dict]:
    policy = PushValueAgent(base, demos, replace(study.ARMS[arm], seed=seed))
    env = stream.ContinualRobotEnvWrapper(max_steps=65)
    rows = []
    for ep in episodes:
        invert = mirrored != (ep.phase_name == "E_rule")
        h = policy.encode(ep.obs_seq, ep.hist_actions, ep.goal_obs)
        d = policy.decide(h)
        servo = policy.servo(d)
        run = fixed_push(env, ep, servo, mirror=invert)
        row = dict(index=ep.episode_idx, key=h.key.hex(), phase=ep.phase_name, side=d.side, parent=d.parent_side,
                   ring=d.ring_id, version=d.ring_version, p=d.probability(d.score, d.side),
                   p_parent=d.probability(d.parent_score, d.side), **run)
        if d.ring_id:
            if policy.replay_score(d, enabled=True) != d.score or policy.replay_score(d, enabled=False) != d.parent_score:
                raise RuntimeError("Counterfactual changed the learner")
            off = fixed_push(env, ep, policy.servo(d, disable_readout=True), mirror=invert)
            row["off"] = off["success"]
            row["changed"] = off["trajectory"] != run["trajectory"]
            if row["changed"] != (d.side != d.parent_side):
                raise RuntimeError("Intervention failed to explain trajectory")
        policy.finish(d, servo, success=run["success"])
        rows.append(row)
    return rows


def evaluate(seed: int, cache: Path) -> dict:
    study.check_seeds([seed])
    torch.set_num_threads(1)
    training = study.source_stream(seed)
    demos = study.source_view(training)
    base, meta = study.load_source(seed, cache, "cuda:0", demos)
    data = _episodes(seed, training)
    runs = {arm: [_roll(seed, base, demos, data.episodes, arm, mirror) for mirror in (False, True)]
            for arm in ARMS}
    print("[paired rules]", seed, len(data.episodes), flush=True)
    return dict(seed=seed, model=meta["state_file_sha256"], integrity=data.integrity, arms=runs)


def summarize(records: list[dict]) -> dict:
    """Verify input equality and aggregate pair success, averaging phases inside each seed."""
    by_phase = {}
    samples = {name: [] for name in (*ARMS, "disabled")}
    keys = set()
    same_sum = 0
    for rec in records:
        first, second = rec["arms"]["full"]
        paired_rows = []
        for i, (left, right) in enumerate(zip(first, second, strict=True)):
            phase = left["phase"]
            if left["key"] in keys:
                raise RuntimeError("History repeated outside a counterfactual pair")
            keys.add(left["key"])
            by_phase.setdefault(phase, dict(n=0, active=0, changed=0, net=0, wins=0, losses=0,
                                            both={k: 0 for k in samples}, success=0, walls=0))
            counter = by_phase[phase]
            counter["n"] += 1
            for x in (left, right):
                delta = int(x["success"]) - int(x.get("off", x["success"]))
                counter["success"] += x["success"]
                counter["walls"] += x["wall"]
                counter["active"] += int(x["ring"] != 0)
                counter["changed"] += int(x.get("changed", False))
                counter["wins"] += int(delta > 0)
                counter["losses"] += int(delta < 0)
                counter["net"] += delta
            both = {}
            for name in ARMS:
                a, b = [rows[i] for rows in rec["arms"][name]]
                for x in (a, b):
                    if x["steps"] != 65 or x["index"] != i or x["key"] != left["key"] or x["phase"] != phase:
                        raise RuntimeError("Unmatched trajectory or history")
                if (i == 0 or name == "no_reward" or a["side"] == b["side"]) and a["trajectory"] != b["trajectory"]:
                    raise RuntimeError("Information leak from reward or duration")
                both[name] = a["success"] and b["success"]
            both["disabled"] = left.get("off", left["success"]) and right.get("off", right["success"])
            for name, hit in both.items():
                counter["both"][name] += hit
            if phase in EVENTS:
                paired_rows.append((phase, both))
            same_sum += sum(x["trajectory"] == rec["arms"]["sum"][j][i]["trajectory"]
                            for j, x in enumerate((left, right)))
        for name in samples:
            samples[name].append(float(np.mean([np.mean([s[name] for p, s in paired_rows if p == phase])
                                                for phase in EVENTS])))
    tests = {k: paired(samples["full"], samples[k]) for k in samples if k != "full"}
    for test, adjusted in zip(tests.values(), holm([v["p_two"] for v in tests.values()])):
        test["p_holm"] = adjusted
    return dict(n_pairs=len(keys), identical_to_sum=same_sum, phases=by_phase, comparisons=tests)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", required=True, type=Path)
    p.add_argument("--directory", type=Path, default=DEFAULT)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--dev", action="store_true")
    args = p.parse_args()
    protocol = json.loads((args.directory / "protocol.json").read_text())
    seeds = list(study.DEV if args.dev else CONFIRMATION)
    if args.workers < 1 or study._file_hashes() != protocol["files"]:
        p.error("Unexpected study setup")
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(evaluate, seed, args.cache_dir) for seed in seeds]
        records = [job.result() for job in jobs]
    summary = summarize(records)
    name = "dev_pairs" if args.dev else "confirmation_pairs"
    study.save_result(args.directory / f"{name}.json.gz", dict(
        seeds=seeds, files=protocol["files"], script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        audit_sha256=sha256(Path(fixed_push.__code__.co_filename).read_bytes()).hexdigest(), records=records))
    (args.directory / f"{name}.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(summary["phases"])


if __name__ == "__main__":
    main()
