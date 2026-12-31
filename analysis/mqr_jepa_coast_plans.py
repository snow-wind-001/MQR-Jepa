"""Rebuild the two Reacher solves and every internal first hit from the submitted inputs."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_e5_runtime as paper

# Bind the legacy paper modules first in E5 processes.
if __name__ == "__main__" and any(x in ("e5", "--version=e5") for x in sys.argv):
    uuid, runtime = paper.device(), paper.start()

from experiments import mqr_jepa_coast_plans as run
from analysis import mqr_jepa_e5_study as alternate
from analysis import mqr_jepa_temporal_replan as replay
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read

sources, sha = run.sources, run.sha


def proposal(version: str, model, pre, rgb: np.ndarray, goal: np.ndarray, history: np.ndarray,
             scale: np.ndarray, log: dict, seen: np.ndarray, u: np.ndarray, physical: np.ndarray) -> None:
    if not len(rgb):
        check(not log and not len(physical), "Decision after all slots terminated")
        return
    x = replay.reconstruct(pre, rgb, goal, history, scale, log["inputs"])
    states, actions = (alternate.forward if version == "e5" else replay.actor)(model, x)
    check(np.array_equal(states, seen) and np.array_equal(actions, u) and
          np.array_equal(replay.inverse(actions, scale), physical), "Wrong model inputs or predicted plan")
    if version == "e5":
        check(log["calls"] == alternate.control.expected(len(rgb), 10), "Wrong E5 call budget")
    else:
        names = ("encoder", "predictor", "intent_actor", "action_encoder")
        check(set(log["calls"]) == set(names)
              and [len(log["calls"][k]) for k in names] == [2, 5, 5, 11], "Wrong E1 call budget")


def independent_mass(physics) -> np.ndarray:
    import mujoco
    out = np.empty((2, 2))
    for v, y in zip(np.eye(2), out, strict=True):
        mujoco.mj_mulM(physics.model.ptr, physics.data.ptr, y, v)
    check(np.array_equal(out, out.T) and np.linalg.eigvalsh(out)[0] > 0., "Invalid joint inertia")
    return out


def physics(env, f, starts: list, views: dict, obs: dict, labels: dict) -> None:
    """Integrate without the wrapper's action repeat. Measure both possible internal hits."""
    live = np.flatnonzero(~labels["hit"])
    check(np.array_equal(obs["slots"], live) and np.array_equal(obs["history"], views["history"])
          and env.action_repeat == 2, "Early stopping, history or step discrepancy")
    by_slot = {int(slot): j for j, slot in enumerate(live)}
    for i, (episode, t) in enumerate(starts):
        p = int(f["ep_offset"][episode])+t
        goal = f["qpos"][p+25]
        env.reset(seed=11+i)
        env.set_state(f["qpos"][p], f["qvel"][p])
        env.set_target_qpos(goal)
        check(env.env.task.qpos_threshold == .05
              and np.array_equal(env.render(), views["rgb"][i]) == labels["same_camera"][i],
              "Different initial camera or target criterion")
        j = by_slot.get(i)
        controls = [*obs["command"][i]]
        if j is not None:
            controls.extend(obs["queue"][j])
        trace, hit = [], False
        for u in controls:
            for _ in range(2):
                step = env.env.step(u.astype(env.action_spec_dtype))
                q = env.env.physics.data.qpos.copy()
                hit = bool(np.max(abs(q-goal)) < .05)
                check(step.last() == hit, "Mismatched internal goal")
                if hit:
                    break
            trace.append(q)
            if hit:
                break
            if len(trace) == 25:
                check(j is not None and np.array_equal(env.render(), obs["observed"][j])
                      and np.array_equal(env.env.physics.data.qvel, labels["velocity"][j])
                      and np.array_equal(independent_mass(env.env.physics), labels["inertia"][j]),
                      "Velocity, inertia or camera reconstruction failed")
        length = len(trace)
        n = min(length, 25)
        check((j is None) == (length <= 25) and n == labels["stop"][i]
              and np.array_equal(trace[:n], labels["path"][i, :n])
              and not labels["path"][i, n:].any(), "Different first sequence")
        if j is None:
            check(hit, "Incomplete Direct prefix")
        else:
            check(hit == labels["success"][j] and length == labels["finish"][j]
                  and (hit or length == 50) and np.array_equal(trace, labels["trajectory"][j, :length])
                  and not labels["trajectory"][j, length:].any(), "Different Direct suffix")


def audit(args, gpu: str, rt) -> None:
    import cv2
    cv2.setNumThreads(1)
    version, pilot = args.version, args.pilot
    folder, cache = run.paths(version, pilot)
    config = run.design(version, pilot, gpu)
    book = sources.signed(folder/"submitted.json")
    cfg, prior, source, _ = run.cameras(pilot)
    check(read(folder/"design.json") == config and book["design"] == sha(folder/"design.json")
          and book["batches"].keys() == cfg["weights"].keys(), "Incomplete independent plans")
    pre = rt.utils.get_img_preprocessor("pixels", "pixels", 224)
    stats, seen = np.array(cfg["scale"]), {}
    with run.math_mode(version), h5py.File(sources.SOURCE, "r", swmr=True) as f, run.native.simulator(run.task) as env:
        env.reset(seed=9)
        env.render()
        check(run.backend.fingerprint(env) == book["physics"] and
              run.backend.graphics(env, "nvidia") == book["renderer"], "Camera or model mismatch")
        for w in TRAIN:
            with run.frozen(version, rt, w) as model:
                for key, batch in book["batches"].items():
                    if cfg["weights"][key] != w:
                        continue
                    views = sources.load(source/key, prior["batches"][key])
                    obs = sources.load(cache/"visible"/key, batch["policy"])
                    evidence = sources.load(cache/"evidence"/key, batch["evidence"])
                    check(set(obs) == {"history", "initial", "command", "nominal", "slots",
                          "current", "queue", "proposed", "observed"}, "Unexpected policy input")
                    slots = obs["slots"]
                    proposal(version, model, pre, views["rgb"], views["goal"], views["history"], stats,
                             batch["calls"]["first"], obs["initial"], obs["nominal"], obs["command"])
                    physics(env, f, cfg["origins"][key], views, obs, evidence)
                    proposal(version, model, pre, obs["observed"], views["goal"][slots],
                             obs["command"][slots, -5:], stats, batch["calls"]["second"],
                             obs["current"], obs["proposed"], obs["queue"])
                    seen[key] = dict(starts=digest(np.array(cfg["origins"][key])), slots=digest(slots),
                                     camera=int(evidence["same_camera"].sum()), size=len(views["history"]))
                    print("Rebuilt unmodified plans", version, key, flush=True)
    check(set(seen) == set(book["batches"]) and config == run.design(version, pilot, gpu),
          "Incomplete plans or stale runtime")
    sources.seal(folder/"audit.json", dict(source=sha(folder/"submitted.json"), batches=seen), args.verify)
    print("Verified unmodified Reacher plans", version, len(seen))


if __name__ == "__main__":
    cli = run.options()
    if cli.version == "e1":
        uuid, runtime = run.boot(cli.version)
    audit(cli, uuid, runtime)
