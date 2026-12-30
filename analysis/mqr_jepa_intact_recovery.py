"""Screen prespecified recovery rules on completed *development* PushT logs.

Only the inputs of an existing t=25 solve determine a new second plan. The
unwrapped Pymunk task supplies evaluation feedback after all candidates have
been computed. Require exact Direct and independent existing control replays.
This does not replace the full upstream E1 planner or official evaluation.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import audit, check, digest, executed, paired, read
from analysis.mqr_jepa_intact_features import unpack
from analysis.mqr_jepa_intact_frame import reconstruct_path
from analysis.mqr_jepa_intact_transport import plan
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_reset as reset

MODES = ("ring", "swap", "sum", "last", "last_forecast", "no_write", "measured_only",
         "no_forecast_gate", "no_progress_gate", "reverse", "damp", "carry", "backtrack")


@dataclass(frozen=True)
class Inputs:
    """Only the two original plans and their predicted displacements, one live slot."""
    first: np.ndarray
    second: np.ndarray
    a: np.ndarray
    b: np.ndarray


def progress(x: Inputs) -> tuple[bool, bool]:
    """Compare measured and projected progress only. The five horizons are predictions."""
    actual = x.second[1] - x.second[0]
    original = x.first[1] - x.first[0]
    projected = x.second[1] - x.second[2:]
    energy = float(actual @ actual)
    return (bool(energy >= .25 * (original @ original)),
            bool((projected**2).sum(1).min() >= .5 * energy))


def recover(x: Inputs, mode: str, gain: float) -> tuple[np.ndarray, dict]:
    """Mix the nominal plan with an inverse readout from a thin action basis."""
    check(mode in MODES and 0. <= gain <= 1., "Unknown recovery mode or gain")
    check(x.first.shape == x.second.shape and x.a.shape == x.b.shape
          and all(np.isfinite(a).all() for a in (x.first, x.second, x.a, x.b)), "Invalid control input")
    actual, projected = progress(x)
    name = {"swap":"swap", "last":"last", "last_forecast":"last", "sum":"sum"}.get(mode, "ring")
    cfg = {"mode":"frame_"+name, "step":.5}
    frame, _ = reconstruct_path(x.first, x.a, cfg)
    if mode != "no_write" and mode != "last_forecast":
        # A single measured transition. The remaining four writes have zero
        # displacement and are exact identities in every reference writer.
        pseudo = np.stack([x.first[0], x.second[1]] + [x.second[0]]*5)
        raw = np.tile(x.a.mean(0), (25, 1))
        frame, _ = reconstruct_path(pseudo, raw, cfg, None if mode == "measured_only" else frame)
    direction = frame[:x.first.shape[1]].T @ (x.second[1]-x.second[0])
    energy = float(np.sqrt(np.square(x.a).sum(1).mean()))
    if mode in ("carry", "backtrack", "damp"):
        direction = x.a.mean(0) * (-1. if mode == "backtrack" else 1.)
    strength = float(np.linalg.norm(direction))
    active = bool((actual or mode == "no_progress_gate") and (projected or mode == "no_forecast_gate")
                  and strength > 1e-6 and energy > 1e-6 and np.linalg.norm(x.a.mean(0)) > 1e-6)
    log = {"stall":actual, "projected_stall":projected, "active":active,
           "confidence":strength, "rms":energy, "read":direction.tolist()}
    if not active or gain == 0.:
        return x.b.copy(), log
    alternative = direction * (energy/strength) * (-1. if mode == "reverse" else 1.)
    if mode == "damp":
        alternative = np.zeros_like(alternative)
    return (1.-gain)*x.b + gain*alternative, log


def records(direct: dict, identity: dict, anchor: dict) -> dict[int, Inputs]:
    """Align both complete plans without any future observation or reward features."""
    check(direct["task"] == "pusht" and direct["split"] == "dev" and direct["actuator"] == "nominal"
          and direct["eval_seed"] not in e1.CANONICAL_SEEDS, "Use only nominal development")
    reset.validate(direct)
    for row in (identity, anchor):
        reset.validate(row, direct["paired_reset"])
        paired(direct, row)
    trace = identity["trace"]
    scale = np.asarray(anchor["trace"]["primitive_mean_scale"])
    check(digest(scale) == trace["action_statistics_sha256"], "Changed action scaler")
    if len(trace["solver_calls"]) == 1:
        return {}
    slots = trace["solver_calls"][1]["slots"]
    z = unpack(trace["identity_latents"][0], direct["n_eval"])
    w = unpack(trace["identity_latents"][1], len(slots))
    blocks = [plan(s, c) for s,c in zip((trace["initial_blocks"],
              anchor["trace"]["plans"][1]["unmodified_plan"]), trace["solver_calls"])]
    first, second = [a*scale[1]+scale[0] for a in blocks]
    return {i:Inputs(z[i], w[j], first[i], second[j]) for j,i in enumerate(slots)}


def initial_states(row: dict, home: Path) -> list[tuple]:
    """Return private physics initial conditions for evaluation only."""
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(home/"datasets/pusht_expert_train.h5", "r") as f:
        o = f["ep_offset"][:]
        starts = [int(o[e])+s for e,s in row["starts"]]
        return [(f["state"][i], f["state"][i+25]) for i in starts]


def simulate(initial: tuple, seed: int, first: np.ndarray, second: np.ndarray) -> tuple[bool, int]:
    """Step frozen commands in the original development task until its first success."""
    from stable_worldmodel.envs.pusht.env import PushT

    env = PushT()
    try:
        env.reset(seed=seed)
        env._set_state(initial[0])
        env._set_goal_state(initial[1])
        controls = np.concatenate((first, second))
        check(controls.shape == (50, 2), "Incomplete budget")
        for t, action in enumerate(controls, start=1):
            check(np.isfinite(action).all(), "Missing command before termination")
            _, _, term, trunc, _ = env.step(action)
            check(not trunc, "Unexpected truncation")
            if term:
                return True, t
        return False, 50
    finally:
        env.close()


def verify_controls(home: Path, direct: dict, anchor: dict, data: dict[int, Inputs]) -> None:
    """Reproduce every outcome and every stop time, including early stops."""
    conditions = initial_states(direct, home)
    for row in (direct, anchor):
        commands = executed(row)
        for i, (success, n_steps) in enumerate(zip(row["episode_successes"], row["trace"]["live_steps"])):
            padded = np.full((50, 2), np.nan, dtype=commands.dtype)
            padded[:len(commands)] = commands[:,i]
            if row is direct and i in data:
                check(np.allclose(padded[:25], data[i].a, atol=2e-6, rtol=3e-6)
                      and np.allclose(padded[25:n_steps], data[i].b[:n_steps-25], atol=2e-6, rtol=3e-6),
                      "Changed nominal command units")
            check(simulate(conditions[i], row["eval_seed"]+i, padded[:25], padded[25:]) ==
                  (bool(success), n_steps), "Physical replay of stored commands failed")


def score(home: Path, direct: dict, proposals: dict[int, tuple]) -> dict:
    """Preserve all early outcomes and use a full 50-step budget for every changed slot."""
    check(sorted(proposals) == [i for i,n in enumerate(direct["trace"]["live_steps"]) if n > 25],
          "Dropped replanning row")
    commands = executed(direct)[:25]
    conditions = initial_states(direct, home)
    detail, rescued, harmed = {}, [], []
    for i,(control, log) in proposals.items():
        before = bool(direct["episode_successes"][i])
        if log["active"]:
            after, stop = simulate(conditions[i], direct["eval_seed"]+i,
                                   commands[:,i], control.astype(commands.dtype))
        else:
            after, stop = before, direct["trace"]["live_steps"][i]
        if after and not before:
            rescued.append(i)
        if before and not after:
            harmed.append(i)
        detail[str(i)] = {**log, "success":after, "steps":stop, "command_digest":digest(control)}
    orig = sum(direct["episode_successes"])
    return {"rows":detail, "active":sum(x["active"] for x in detail.values()),
            "exposed_successes":sum(int(direct["episode_successes"][i])
                                    for i,(_,log) in proposals.items() if log["active"]),
            "rescued":rescued, "harmed":harmed, "n":direct["n_eval"], "direct":orig,
            "adapted":orig+len(rescued)-len(harmed)}


def draws(folder: Path, home: Path):
    summary = read(folder/"summary.json")
    check(summary["tasks"] == ["pusht"] and summary["split"] == "dev"
          and summary == audit(folder, home), "Unverified development records")
    paths = sorted(folder.glob("dev-pusht-s*-e*-direct.json"))
    check(len(paths) == summary["n_cells"], "Incomplete draw list")
    for path in paths:
        key = path.stem.removesuffix("-direct")
        base = read(path)
        identity, anchor = [read(folder/f"{key}-{mode}.json") for mode in ("identity","frame_ring")]
        data = records(base, identity, anchor)
        yield key, base, anchor, data


def report(folder: Path, home: Path) -> dict:
    result = {}
    for key, base, anchor, data in draws(folder, home):
        candidates = {f"{mode}_{gain}":{i:recover(x, mode, gain) for i,x in data.items()}
                      for mode in MODES for gain in (.5, 1.)}
        verify_controls(home, base, anchor, data)
        result[key] = {name:score(home, base, proposals) for name, proposals in candidates.items()}
        for name,item in result[key].items():
            print(key, name, item["active"], item["adapted"], item["rescued"], item["harmed"], flush=True)
    return {"scope":"screening_pusht_only", "draws":result, "summary_sha256":e1.sha256_file(folder/"summary.json"),
            "sources":{p.name:e1.sha256_file(p) for p in (Path(__file__), ROOT/"analysis/mqr_jepa_intact_frame.py",
                                                            ROOT/"experiments/mqr_jepa_intact_reset.py")}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--home", type=Path, default=e1.DEFAULT_HOME)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    out = args.folder/"recovery_screen.json"
    result = report(args.folder, args.home)
    if args.verify or out.exists():
        check(read(out) == result, "Screening replay changed")
    else:
        e1.write_json(out, result)


if __name__ == "__main__":
    main()
