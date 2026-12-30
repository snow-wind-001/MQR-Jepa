"""Reconstruct endpoint updates, three-frame windows, executions and clocks independently."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_cube_replay as paired
from analysis import mqr_jepa_temporal_replan as earlier
from analysis.mqr_jepa_intact_audit import TASKS, check, executed, read
from experiments import mqr_jepa_context as run

prior, clips, sha = run.prior, run.clips, run.sha
METHODS = ("direct", "raw", "repeat", "time", "shift", "instant", "sum", "lag", "swap", "rbf",
           "ring", "negative", "short", "reverse", "no_motor")


def estimate(z: np.ndarray, u: np.ndarray, name: str) -> np.ndarray:
    """Use explicit trigonometry for SO(d) or Euclidean distances for the control kernel."""
    if name in ("raw", "repeat", "direct"):
        return np.zeros((len(z), 2))
    if name == "shift":
        return np.ones((len(z), 2))
    base = np.broadcast_to(np.arange(3., 5.)/5, (len(z), 2))
    if name == "time":
        return base
    if name == "rbf":
        visual = z[:, 3:].astype(float)-z[:, :1]
        action = u.astype(float).reshape(len(u), 5, 5, -1).sum(2).cumsum(1)[:, 2:]/5
        x = np.concatenate((visual/np.sqrt(2*visual.shape[-1]), action/np.sqrt(2*action.shape[-1])), -1)
        to_zero = np.exp(-.5*np.linalg.norm(x, axis=2)**2)
        to_end = np.exp(-.5*np.linalg.norm(x-x[:, -1:], axis=2)**2)
        delta = 1.+to_end-to_zero-to_zero[:, -1:]
    else:
        mode = name if name in ("instant", "sum", "lag", "swap") else "ring"
        state = earlier.ref.prefix_features(z, u, mode)[:, 2:]
        origin = np.zeros(state.shape[-1])
        origin[-1] = 1.
        delta = np.einsum("btk,bk->bt", state-origin, state[:, -1]-origin)
    beta = np.clip((base+delta[:, :-1])/(1.+delta[:, -1:]), 0., 1.)
    return -beta if name == "negative" else beta


def stage(name: str, z: np.ndarray, u: np.ndarray, x: np.ndarray, history: np.ndarray,
          coefficient: np.ndarray) -> tuple:
    """Rebuild using separately adjudicated coefficients before touching the actor."""
    actual = estimate(z, u, name)
    gap = float(np.max(np.abs(actual-coefficient)))
    check(coefficient.shape == actual.shape and gap <= 1.e-12, "Wrong path readout")
    frames = [x]
    last = history[:, 0]
    commands = [last]
    if name != "direct":
        error = x.astype(float)-z[:, 5].astype(float)
        for i in (4, 3):
            if i == 3 and name == "short":
                continue
            past = (z[:, i]+error*coefficient[:, i-3:i-2]).astype(z.dtype)
            frames.insert(0, x if name == "repeat" else past)
            command = last if i == 4 else u[:, 3]
            commands.insert(0, np.zeros_like(command) if name == "no_motor" else command)
        if name == "reverse":
            frames[0], frames[1] = frames[1], frames[0]
    return np.stack(frames, 1), np.stack(commands, 1), gap


@torch.inference_mode()
def reproduce(model, x: torch.Tensor, y: torch.Tensor, g: torch.Tensor) -> tuple:
    """Direct actor and sliding predictor without the extension hook or rollout_one_step."""
    past = y[:, :-1]
    last = y[:, -1:]
    predictions, plan = [], []
    for t in range(5):
        intent = model.goal_intent(x[:, -1], g, 5-t)
        h = model.action_encoder(last)[:, -1]
        u = model.intent_actor.action_mean(x[:, -1], intent, h)
        plan.append(u)
        last = u[:, None]
        past = torch.cat((past, last), 1)[:, -3:]
        point = model.predict(x[:, -3:], model.action_encoder(past))[:, -1:]
        predictions.append(point)
        x = torch.cat((x, point), 1)
    return torch.cat(predictions, 1).cpu().numpy(), torch.stack(plan, 1).cpu().numpy()


def budget(calls: dict, name: str, n: int, a: int) -> None:
    size = {"direct": 1, "short": 2}.get(name, 3)
    windows = [min(3, size+i) for i in range(5)]
    expected = {"encoder":[[[n, 3, 224, 224]]]*2, "intent_actor":[[[n, 192]]*3]*5,
                "predictor":[[[n, k, 192]]*2 for k in windows],
                "action_encoder":[[[n, 1, a]]]+[v for k in windows for v in ([[n, 1, a]], [[n, k, a]])]}
    check(calls == expected, "Changed forward budget")


def verify_model(model, pre, stats: np.ndarray, seen: np.ndarray, u: np.ndarray, plans: dict, log: dict) -> dict:
    slots = log["slots"]
    per_slot = (3*seen.shape[-1]+u.shape[-1])*u.dtype.itemsize+16
    check(log["stored"] == {k:len(u)*per_slot for k in METHODS[1:]}, "Unexpected stored context")
    if not slots:
        check(not log["calls"] and not plans["live"], "Unexpected plan")
        return {}
    live = plans["live"]
    earlier.verify_input(model, pre, live["rgb"], live["target"], live["history"], stats, log["inputs"],
                         live["seen"], live["nominal"])
    info = earlier.reconstruct(pre, live["rgb"], live["target"], live["history"], stats, log["inputs"])
    z = np.delete(seen[slots], 1, axis=1)
    x = live["seen"][:, 0]
    device = next(model.parameters()).device
    target = torch.tensor(live["seen"][:, 1], device=device)
    checks = {}
    check(set(log["calls"]) == set(METHODS), "Missing activity records")
    for name in METHODS:
        budget(log["calls"][name], name, len(x), u.shape[-1])
        row = plans[name]
        check(np.array_equal(row["actions"][:, 0], live["nominal"][:, 0]), "Wrong first actor action")
        if name == "direct":
            check(np.array_equal(row["actions"], live["nominal"]), "Changed Direct proposal")
            continue
        frames, commands, gap = stage(name, z, u[slots], x, info["action"].numpy(), row["beta"])
        check(np.array_equal(row["initial"], frames) and np.array_equal(row["previous"], commands),
              "Forecast history drift")
        prediction, proposal = reproduce(model, torch.tensor(frames, device=device),
                                         torch.tensor(commands, device=device), target)
        check(np.array_equal(prediction, row["forecast"]) and np.array_equal(proposal, row["actions"]),
              "Changed three-frame prediction or policy "+name)
        checks[name] = dict(max_beta_error=gap, weights=row["beta"].tolist(),
                            plan_changed=int((proposal != live["nominal"]).any((1, 2)).sum()))
    return checks


def decisions(task: str, rows: dict) -> dict:
    result = {}
    for name in METHODS:
        arm = rows[name]
        effect = earlier.common(arm, rows["direct"], task)
        compared = earlier.common(rows["ring"], arm, task)
        check(all(j == 0 or j >= 31 for j in effect["first"]+compared["first"]), "Effect too early")
        result[name] = dict(hits=arm["hits"].tolist(), stops=arm["stops"].tolist(),
                            count=int(arm["hits"].sum()), vs_direct=effect, ring_minus=compared)
    return result


def audit(args) -> None:
    gpu = prior.e1.bind_gpu()
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    spec = run.design(gpu, args.scope, args.pilot)
    folder, cache = run.paths(args.scope, args.pilot)
    parent, index, _ = run.source(args.scope)
    file = folder / "submitted.json"
    data = read(file)
    check(spec == read(folder / "design.json") and data["design"] == sha(folder / "design.json")
          and list(METHODS) == spec["modes"], "Changed experiment")
    if not args.pilot:
        check(read(file.with_suffix(".verified.json")) == {"record":sha(file)}, "Missing second submission")
    report = dict(source=sha(file), batches={})
    cube = args.scope == "cube"
    pre, _ = earlier.image.preprocess()
    with paired.paired_reset() if cube else nullcontext() as trace, sdpa_kernel_context("math"):
        for task, w in run.earlier.grid(args.scope, args.pilot):
            base, stats, seen, u = prior.starts(task, w, args.scope == "nvidia")
            key = prior.kernel.name(task, w, base["eval_seed"])
            stage_data = data["batches"][key]
            log = stage_data["log"]
            plans = earlier.read_case(cache / key, stage_data)
            check(set(plans) == {*METHODS, "live"}, "Wrong intervention set")
            if cube and not args.pilot:
                earlier.prefix.audit_cube(cache / key, {k:plans[k] for k in METHODS},
                                          read(folder / "cube_positions.json")[key])
            first = run.earlier.parent_rows(parent, index, key, "direct")
            check(np.array_equal(first["actions"], u), "Changed original prefix")
            with prior.kernel.load_model(evaluator, task, w) as model, prior.simulator(task) as env, \
                    h5py.File(clips.HOME/"datasets"/(TASKS[task]+".h5"), "r", swmr=True) as raw:
                archive = run.earlier.view(task, raw, base["starts"])
                earlier.verify_archive(pre, base, archive, stats, seen, u, model)
                checks = verify_model(model, pre, stats, seen, u, plans, log)
                physics = earlier.physical(env, task, archive, base, first, log, plans, stats)
            original = executed(base)
            d = plans["direct"]
            check(d["hits"].tolist() == base["episode_successes"] and
                  d["stops"].tolist() == base["trace"]["live_steps"] and
                  all(np.array_equal(d["sent"][i, :n], original[:n, i]) for i, n in enumerate(d["stops"])),
                  "Different Direct control")
            report["batches"][key] = dict(checks=checks, physics=physics, starts=base["starts"],
                                          summary={} if args.pilot else decisions(task, plans))
            del model
            torch.cuda.empty_cache()
            print("Rebuilt context", key, flush=True)
    if cube:
        report["reset"] = trace
    check(report["batches"].keys() == data["batches"].keys() and sha(file) == report["source"]
          and run.design(gpu, args.scope, args.pilot) == spec, "Missing or changed batch")
    if not args.pilot:
        scores = folder / "outcomes.json"
        clips.save(scores, report, args.verify)
        if args.verify:
            clips.save(scores.with_suffix(".verified.json"), {"record":sha(scores)}, False)
    print("Verified context replay", args.scope, len(report["batches"]), len(METHODS), flush=True)


if __name__ == "__main__":
    audit(run.earlier.options(__doc__))
