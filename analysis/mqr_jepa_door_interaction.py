"""Check native hits and exact shortcut ceilings before scoring either action."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_door_pairs as pairs
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_door_interaction as task

door, data, fit = task.door, task.data, task.fit


def upper_bound(keys: list, right: np.ndarray) -> float:
    """Best deterministic classification accuracy using only the supplied information."""
    table = defaultdict(lambda: [0, 0])
    for key, y in zip(keys, right, strict=True):
        table[key][int(y)] += 1
    return sum(max(entry) for entry in table.values()) / len(right)


def limitations(before: list, goals: list, actions: np.ndarray, right: np.ndarray) -> dict:
    view = list(zip(before, goals, strict=True))
    available = {"commands": [(g, x.tobytes()) for g, x in zip(goals, actions, strict=True)],
                 "camera": view,
                 "multiset": [(k, tuple(sorted(map(tuple, u)))) for k, u in zip(view, actions, strict=True)]}
    for j in range(2):
        available["axis"+str(j)] = [(k, x[:, j].tobytes()) for k, x in zip(view, actions, strict=True)]
    for j in range(11):
        available["block"+str(j)] = [(k, x[j*5:j*5+5].tobytes())
                                      for k, x in zip(view, actions, strict=True)]
    return {name: upper_bound(keys, right) for name, keys in available.items()}


def execute(env, cases, logs, key):
    """Replay state resets and both opposite actions from exactly the same body state."""
    images = {k: [] for k in ("before", "anchor", "current", "goal", "actions", "choices")}
    hit, states, before, goals = [], [], [], []
    blank = None
    for j, (case, record) in enumerate(zip(cases, logs, strict=True)):
        pairs.verify_pairs(case)
        for i, commands in enumerate(case.motors):
            env.reset(seed=11+2*j+i)
            env._set_goal_state(case.goal.copy())
            env._set_state(case.start.copy())
            start = env.render().copy()
            anchors = [digest(start)]
            for k, u in enumerate(commands, 1):
                _, _, reached, timeout, _ = env.step(u.copy())
                check(not reached and not timeout, "Premature success")
                if k == 5:
                    anchor = env.render().copy()
                    anchors.append(digest(anchor))
                elif k % 5 == 0:
                    blank = pairs.check_camera.hidden_image(env)
                    anchors.append(digest(blank))
            check(anchors == record["images"] and len(anchors) == 12, "Different visible history")
            p = env.agent_position.numpy().copy()
            states.append(p)
            images["before"].append(start)
            images["anchor"].append(anchor)
            images["actions"].append(commands)
            images["choices"].append(case.probes)
            images["current"].append(env.render().copy())
            env._set_state(case.goal.copy())
            goal = env.render().copy()
            images["goal"].append(goal)
            before.append(tuple(anchors))
            goals.append(digest(goal))
            first = []
            for probe in case.probes:
                env._set_state(p.copy())
                success = 0
                for step, a in enumerate(probe, 1):
                    _, _, ok, timeout, _ = env.step(a.copy())
                    check(not timeout, "Truncated probe")
                    if ok:
                        success = step
                        break
                first.append(success)
            hit.append(first)
        check(digest(np.stack(states[-2:])) == record["positions"], "Different positions")
    result = np.asarray(hit)
    right = result[:, 1] == 5
    check(np.all(np.sort(result, axis=1) == [0, 5]) and np.array_equal(right, key[:, 1:].prod(1) > 0)
          and (right[::2] != right[1::2]).all(), "Ambiguous or incorrectly paired actions")
    raw = {k: np.stack(v) for k, v in images.items()}
    limits = limitations(before, goals, raw["actions"], right)
    check(set(limits.values()) == {.5}, "Detectable leakage through a shortcut")
    return {**raw, "empty": blank}, result > 0, np.stack(states), limits


@torch.inference_mode()
def main() -> None:
    args = door.options()
    gpu = data.setup()
    trial = int(bool(args.pilot))
    folder, cache = task.paths(args.pilot)
    cases, key = task.scenarios(1 if trial else 16)
    cfg = task.design(gpu, args.pilot, cases)
    record = signed(folder / "submitted.json")
    check(cfg == read(folder / "design.json") and record["design"] == sha(folder / "design.json"),
          "Changed crossed scenarios")
    with data.room.native.simulator("tworoom") as env:
        obs, hit, pos, limits = execute(env, cases, record["frames"], key)
    check(record["raw"] == {k: digest(v) for k, v in obs.items()}, "Different camera")
    src, a = fit.source("pilot", gpu)
    empty = torch.from_numpy(a["hidden"]).to("cuda:0")
    units = np.asarray(src["scale"])
    scores = {}
    for s in cfg["models"]:
        models = door.er.observers(int(s), trial, empty.new_tensor(units), empty)
        codes = {k: np.concatenate([pairs.check_camera.independent(models.frozen, obs[k][i:i+128])
                                    for i in range(0, len(hit), 128)])
                 for k in ("before", "anchor", "goal", "current")}
        truth = codes.pop("current")
        view = door.camera_view(codes, obs["actions"], obs["choices"], units, empty)
        saved = fit.archive.retrieve(cache / (s+".npz"), record["arrays"][s])
        scores[s] = {}
        gain = door.infer.calibrate(models.chart, view.prefix, models.stats).gain
        for k in door.SENSORS:
            x = (torch.from_numpy(truth).to(empty.device) if k == "clean" else
                 pairs.audit.manual(models, view.prefix, k, gain))
            check(np.array_equal(x.cpu().numpy(), saved[k]), "Different estimated state")
            for own in ([False, True] if k.startswith("window_") else [False]):
                model = models.window if own else models.frozen
                costs = pairs.manual_costs(model, x, view.goal, view.candidates).cpu().numpy()
                check(np.array_equal(costs, saved[k+("_own" if own else "_cost")]), "Different ranking")
                metrics = pairs.evaluate(saved[k], costs, truth, hit)
                passed = hit[np.arange(len(hit)), costs.argmin(1)]
                metrics["all_eight"] = int(passed.reshape(-1, 8).all(1).sum())
                scores[s][k+("_own" if own else "")] = metrics
        check(scores[s]["sum"]["success"] == len(cases) and scores[s]["sum"]["both"] == 0,
              "Exact integral violated the bound")
        del models
    fit.seal(folder / "audit.json", dict(submission=sha(folder / "submitted.json"), limits=limits,
             probe_success=hit.tolist(), positions=pos.tolist(), scores=scores), args.verify)
    print("Verified interaction choices", len(cases), len(scores), flush=True)


if __name__ == "__main__":
    main()
