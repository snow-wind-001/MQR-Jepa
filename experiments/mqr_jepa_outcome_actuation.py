"""Additional matched tests of first contact, frozen JEPA actuation and hidden motor reversal.

Only the live controller sees outcomes, one per episode. Counterfactual policies
receive exactly its pre-feedback option, then roll out independently in MuJoCo.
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

from analysis.mqr_jepa_outcome_validation import DEFAULT, holm, paired
from experiments import mqr_jepa_outcome_control as study
from mqr.jepa import continual_stream_v4 as stream
from mqr.jepa import push_actuation, push_controller
from mqr.jepa.grow_world_model import MQRJEPAGrowWorldModel
from mqr.jepa.push_actuation import ActuatorProbe, LatentActionFit, aligned_action
from mqr.jepa.push_controller import OutcomePushController
from mqr.jepa.push_value import PushValueAgent, ValueConfig


PHASES = ("C", "E", "ice")
ARMS = ("plain", "aligned", "ignore", "reset", "velocity", "jepa")
EXTRA = ("effect", "effect_reset", "inverse", "checked")
CONFIRMATION = tuple(range(16001, 16032, 2))


def _sources() -> dict[str, str]:
    paths = [Path(__file__), Path(push_actuation.__file__), Path(push_controller.__file__)]
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}


def _record(actions: list, success: bool, wall: bool, probe: ActuatorProbe, first: np.ndarray) -> dict:
    a = np.stack(actions)
    return dict(success=success, wall=wall, steps=len(a), chosen=probe.sign, errors=probe.errors,
                proposed=probe.proposed, velocity_errors=probe.velocity_errors,
                actions=sha256(a.tobytes()).hexdigest(), first=a[0].tolist(), second=a[1].tolist(),
                successor=sha256(first.tobytes()).hexdigest())


def _live(env: stream.ContinualRobotEnvWrapper, ep: stream.StreamEpisodeV4, policy: OutcomePushController) -> dict:
    """Consume actual physical telemetry in order. Leave outcome feedback pending."""
    obs, mem = study.reset(env, ep)
    states, commands = [obs], []
    previous = ep.prev_action
    wall = False
    for i in range(env.max_steps):
        command = policy.act(obs, i, previous)
        nxt, info = env.step_physics(command, mem_4d=mem)
        policy.observe_transition(obs, command, nxt, info)
        commands.append(command)
        states.append(nxt)
        obs, previous = nxt, command
        wall |= bool(info["contact_violation"])
        if info["reached"] and not wall:
            break
    score = _record(commands, bool(info["reached"] and not wall), wall, policy._probe, states[1])
    return dict(score=score, states=np.stack(states), commands=np.stack(commands))


def _branch(env: stream.ContinualRobotEnvWrapper, ep: stream.StreamEpisodeV4, arm: str, agent: PushValueAgent,
            reset_model: MQRJEPAGrowWorldModel, fits: dict[str, LatentActionFit] | None = None) -> dict:
    """Replay from the same state, without updating a single bit of the learner."""
    decision = agent.current
    assert decision is not None
    ctrl = agent.servo(decision)
    model = reset_model if arm in ("reset", "effect_reset") else agent.model
    mode = {"plain": "none", "aligned": "none", "reset": "jepa",
            "checked": "effect", "effect_reset": "effect"}.get(arm, arm)
    probe = ActuatorProbe(mode, decision.side, (fits or {}).get(arm), check_velocity=arm == "checked")
    obs, mem = study.reset(env, ep)
    actions = []
    for t in range(env.max_steps):
        if not probe.sign:
            command = probe.start(model, ctrl.flow, obs)
        else:
            target = ctrl.action(obs) if arm == "plain" else aligned_action(ctrl, obs)
            command = target * probe.sign
        nxt, info = env.step_physics(command, mem_4d=mem)
        if t == 0:
            first = nxt
        if not probe.sign:
            probe.resolve(model, nxt)
        actions.append(command)
        ctrl.observe(obs, command * probe.sign, nxt, contact=info["pusher_cube_contact"],
                     wall=info["contact_violation"])
        obs = nxt
        if info["reached"] and not ctrl.wall:
            break
    return _record(actions, bool(info["reached"] and not ctrl.wall), ctrl.wall, probe, first)


def _validate_pair(pair: dict, live: dict, actual: str) -> None:
    factual = "checked" if "checked" in pair[actual] else "jepa"
    if pair[actual][factual] != live:
        raise RuntimeError("Counterfactual replay failed to reproduce the real control")
    for arms in pair.values():
        tested = [name for name in arms if name not in ("plain", "aligned")]
        for key in ("first", "successor"):
            if any(arms[arm][key] != arms["jepa"][key] for arm in tested):
                raise RuntimeError("Probe ablation changed the first action or observation")
        for name in tested:
            r = arms[name]
            if name == "ignore":
                continue
            expected = 1 if r["errors"][0] <= r["errors"][1] else -1
            if expected != r["proposed"]:
                raise RuntimeError("Latent proposal mismatch")
            if name == "checked":
                if r["errors"] != arms["effect"]["errors"] or r["velocity_errors"] != arms["velocity"]["errors"]:
                    raise RuntimeError("Verification changed the independent forecasts")
                v = r["velocity_errors"]
                if 4 * min(v) < max(v):
                    expected = arms["velocity"]["chosen"]
            if r["chosen"] != expected or (r["actions"] == arms["ignore"]["actions"]) != (expected == 1):
                raise RuntimeError("Selected convention does not explain subsequent control")
    if pair["normal"]["jepa"]["first"] != pair["reversed"]["jepa"]["first"]:
        raise RuntimeError("Hidden polarity affected the first action")


def _intervene(ep: stream.StreamEpisodeV4, polarity: int) -> stream.StreamEpisodeV4:
    """Change only the navigation motor convention, keeping the original staging history."""
    return replace(ep, env_params=dict(ep.env_params, force_sign=float(polarity)))


@torch.no_grad()
def evaluate(seed: int, cache: Path, n: int, calibrated: bool = False) -> dict:
    study.check_seeds([seed])
    torch.set_num_threads(1)
    training = study.source_stream(seed)
    demos = study.source_view(training)
    model, meta = study.load_source(seed, cache, "cuda:0", demos)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        initial = MQRJEPAGrowWorldModel(model.cfg)
    reset_model = model.clone_model().eval().requires_grad_(False)
    reset_model.predictor.load_state_dict(initial.predictor.state_dict())
    phases = (*stream.build_default_stream_phases(episodes_per_phase=n),
              stream.StreamPhaseSpec("ice", n, physics_shift="slippery_ice"))
    data = stream.build_continual_stream_v4(
        seed * 1009 + 421, cfg=stream.ContinualStreamConfig(episodes_per_phase=n),
        phases=phases, train_episodes_for_overlap_check=training)
    if not data.integrity["integrity_passed"] or data.integrity["exact_overlap"]:
        raise RuntimeError("Overlap in transfer test")
    policy = OutcomePushController(model, demos, ValueConfig(seed=seed), align=True,
                                   actuator="effect" if calibrated else "jepa", check_velocity=calibrated)
    fits = {}
    if calibrated:
        fits = dict(checked=policy.calibration, effect=policy.calibration,
                    effect_reset=LatentActionFit.fit(reset_model, demos, "effect"),
                    inverse=LatentActionFit.fit(model, demos, "inverse"))
    env = stream.ContinualRobotEnvWrapper()
    if not env._use_v4_env:
        raise RuntimeError("Requires real PushCube v4 contact simulation")
    rng = np.random.default_rng(seed * 1009 + 423)
    rows = []
    for ep in data.episodes:
        sign = 1 if ep.is_noise_phase else int(rng.choice([-1, 1]))
        policy.reset_episode(ep.goal_obs, pre_obs_seq=ep.obs_seq, pre_act_seq=ep.hist_actions)
        d = policy.agent.current
        record = _live(env, _intervene(ep, sign), policy)
        live = record["score"]
        side = d.side
        row = dict(index=ep.episode_idx, phase=ep.phase_name, sign=sign,
                   side=side, correct=side == ep.regime, ring=d.ring_id, flow_ok=d.history.flow.reliable,
                   live=live, probe=policy._probe.mode)
        if ep.phase_name in PHASES:
            if not d.history.flow.reliable:
                raise RuntimeError("Cannot compare actuator choices on unidentifiable motion")
            pair = {name: {arm: _branch(env, _intervene(ep, polarity), arm, policy.agent, reset_model, fits)
                           for arm in (ARMS + EXTRA if calibrated else ARMS)}
                    for name, polarity in (("normal", 1), ("reversed", -1))}
            _validate_pair(pair, live, "normal" if sign == 1 else "reversed")
            row["pair"] = pair
        x = record["states"]
        policy.observe_episode_end(x[:-1], record["commands"], x[1:], success=live["success"])
        rows.append(row)
    if policy.agent.interactions != len(rows):
        raise RuntimeError("Unexpected updates from a counterfactual")
    print("[actuation]", seed, sum(r["live"]["success"] for r in rows), "of", len(rows), flush=True)
    return dict(seed=seed, model=meta["state_file_sha256"], integrity=data.integrity, rows=rows)


def summarize(records: list[dict]) -> dict:
    """Use the seed as the unit, with both motor conventions matched within episode."""
    rows = [r for rec in records for r in rec["rows"]]
    aggregate = {}
    for phase in dict.fromkeys(r["phase"] for r in rows):
        group = [r for r in rows if r["phase"] == phase]
        aggregate[phase] = dict(n=len(group), correct_side=sum(r["correct"] for r in group),
                                success=sum(r["live"]["success"] for r in group),
                                wall=sum(r["live"]["wall"] for r in group),
                                probed=sum(r["probe"] != "none" for r in group),
                                corrected=sum(r["live"]["proposed"] not in (None, r["live"]["chosen"]) for r in group),
                                wrong_proposal=sum(r["live"]["proposed"] not in (None, r["sign"]) for r in group),
                                wrong_sign=sum(r["sign"] != r["live"]["chosen"] for r in group))
    matched = {}
    for phase in PHASES:
        subset = [r["pair"] for r in rows if r["phase"] == phase]
        matched[phase] = {}
        for name, sign in (("normal", 1), ("reversed", -1)):
            summary = {}
            for arm in subset[0][name]:
                runs = [s[name][arm] for s in subset]
                gains = [int(s[name][arm]["success"]) - int(s[name]["ignore"]["success"]) for s in subset]
                summary[arm] = dict(n=len(runs), success=sum(r["success"] for r in runs),
                                    wall=sum(r["wall"] for r in runs),
                                    correct_sign=sum(r["chosen"] == sign for r in runs),
                                    steps=float(np.mean([r["steps"] for r in runs])),
                                    changed_vs_ignore=sum(s[name][arm]["actions"] != s[name]["ignore"]["actions"]
                                                          for s in subset),
                                    wins_vs_ignore=gains.count(1), losses_vs_ignore=gains.count(-1))
                if runs[0]["errors"] is not None:
                    summary[arm].update(true_mse=float(np.mean([r["errors"][int(sign < 0)] for r in runs])),
                                        opposite_mse=float(np.mean([r["errors"][int(sign > 0)] for r in runs])))
            matched[phase][name] = summary

    def rates(arm: str, signs: tuple[str, ...], phases: tuple[str, ...]) -> list[float]:
        return [float(np.mean([r["pair"][sign][arm]["success"] for r in rec["rows"]
                               if r["phase"] in phases for sign in signs])) for rec in records]

    comparisons = {}
    for key, subset in (("ce", ("C", "E")), ("ice", ("ice",))):
        for arms, signs in ((("aligned", "plain"), ("normal",)),
                            (("jepa", "aligned"), ("normal",)),
                            (("jepa", "ignore"), ("reversed",)),
                            (("jepa", "reset"), ("normal", "reversed")),
                            (("jepa", "velocity"), ("normal", "reversed"))):
            comparisons["_".join((key, *arms))] = paired(*(rates(arm, signs, subset) for arm in arms))
        if "checked" in matched["C"]["normal"]:
            for a, b in (("effect", "jepa"), ("effect", "inverse"), ("effect", "effect_reset"),
                         ("checked", "effect"), ("checked", "velocity")):
                comparisons["_".join((key, a, b))] = paired(
                    *(rates(arm, ("normal", "reversed"), subset) for arm in (a, b)))
    for result, adj in zip(comparisons.values(), holm([v["p_two"] for v in comparisons.values()])):
        result["p_holm"] = adj
    return dict(live=aggregate, paired=matched, comparisons=comparisons)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--directory", type=Path, default=DEFAULT)
    parser.add_argument("--workers", type=int, default=4)
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument("--dev", action="store_true")
    cohort.add_argument("--confirmation", action="store_true", help="Evaluate the separate calibration cohort")
    parser.add_argument("--calibrated", action="store_true", help="Enable effect calibration and velocity check")
    args = parser.parse_args()
    protocol = json.loads((args.directory / "protocol.json").read_text())
    seeds = list(CONFIRMATION) if args.confirmation else protocol["dev" if args.dev else "seeds"]
    expected = CONFIRMATION if args.confirmation else (study.DEV if args.dev else study.REPLICATION)
    if (study._file_hashes() != protocol["files"] or tuple(seeds) != expected
            or args.workers < 1):
        parser.error("Expected matched models and a positive worker count")
    files = _sources()
    n = 16
    calibrated = args.calibrated or args.confirmation
    if args.confirmation:
        plan = json.loads((args.directory / "actuation_protocol.json").read_text())
        if (files != plan["files"] or seeds != plan["seeds"] or n != plan["n"]
                or list(ARMS + EXTRA) != plan["arms"]):
            raise RuntimeError("Unexpected calibration protocol")
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(evaluate, s, args.cache_dir, n, calibrated) for s in seeds]
        records = [j.result() for j in jobs]
    if _sources() != files:
        raise RuntimeError("Implementation changed during replay")
    prefix = "confirmation" if args.confirmation else ("dev" if args.dev else "replication")
    if [r["seed"] for r in records] != seeds or any(len(r["rows"]) != 9 * n for r in records):
        raise RuntimeError("Missing seeds or episodes")
    if not args.confirmation:
        reference = json.loads((args.directory / (prefix + "_summary.json")).read_text())
        for rec, ref in zip(records, reference["summaries"]["short"]["seeds"], strict=True):
            if rec["seed"] != ref["seed"] or rec["model"] != ref["cache"]:
                raise RuntimeError("Wrong source model")
    result = summarize(records)
    dest = args.directory / (prefix + ("_calibrated" if calibrated else "_actuation"))
    study.save_result(dest.with_suffix(".json.gz"), dict(files=files, source_hashes=protocol["files"],
                                                         seeds=seeds, n=n, records=records))
    dest.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["live"])


if __name__ == "__main__":
    main()
