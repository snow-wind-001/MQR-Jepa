"""Independent offset reconstruction, native first-hit and separate uninterrupted replays."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, executed, read
from experiments import mqr_jepa_terminal_probe as run

OUTPUT = run.OUTPUT.parent/"replay.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_terminal_hold_protocol.md"
NAMES = (*run.probe.ARMS, "clip_only")


def normalized(x: np.ndarray, threshold: float = 1.e-10) -> np.ndarray:
    r = np.linalg.norm(x)
    return x/r if r > threshold else x*0.


def angle_map(m: str, trace: np.ndarray, sent: np.ndarray) -> np.ndarray:
    """Rotate a thin frame using a two-reflection construction at half angle."""
    f = np.eye(len(trace[0])+2)[:, -2:]
    for j in ((0, 2, 1, 3, 4) if m == "swap" else range(5)):
        z = trace[j+2]-trace[0 if not j else j+1]
        a = sent[j*5:j*5+5].mean(0)
        if min(np.linalg.norm(z), np.linalg.norm(a)) <= 1.e-6:
            continue
        x = normalized(a)
        y = np.r_[normalized(z), 0., 0.]
        if m in ("sum", "last"):
            f = (f if m == "sum" else f*0.)+np.outer(y, x)
            continue
        u = normalized(f@x)
        if np.linalg.norm(y-u*(y@u)) <= 1.e-6:
            continue
        bisect = normalized(u+normalized(u+y))
        for v in (u, bisect):
            f -= 2.*np.outer(v, v@f)
    if m in ("ring", "swap"):
        check(abs(f.T@f-np.eye(2)).max() < 1.e-11, "Nonorthogonal frame")
    return f


def directions(first: np.ndarray, second: np.ndarray, sent: np.ndarray) -> tuple[np.ndarray, dict]:
    x, y = first[-1]-first[0], second[-1]-second[0]
    k = 2.*(x@y)/max(1.e-24, x@x+y@y)
    gap = second[1]-second[-1]
    feedback = k*(first[-1]-second[0])
    f = {m: angle_map(m, first, sent) for m in ("ring", "swap", "sum", "last")}
    axes = {m: normalized(v[:-2].T@(gap+feedback)) for m, v in f.items()}
    axes.update(no_feedback=normalized(f["ring"][:-2].T@gap),
                only_feedback=normalized(f["ring"][:-2].T@feedback),
                initial=normalized(sent[0]), mean=normalized(sent.mean(0)),
                right=[1., 0.], left=[-1., 0.], up=[0., 1.], down=[0., -1.])
    return np.array(list(f.values())), axes


def offsets(recorded: dict, weight: int, stats: np.ndarray) -> tuple[dict, float]:
    ids, p, s, sent = run.inputs(weight, stats)
    with np.load(run.CACHE/f"s{weight}.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    check(recorded["slots"] == ids.tolist() and recorded["arrays"] == {k: digest(v) for k, v in data.items()},
          "Changed prior decisions")
    sigma = np.sqrt((stats[1]**2).mean())
    theta = np.linspace(0., np.pi, 11)
    r = np.sin(theta)
    trajectory = np.diff(r*np.exp(2.j*theta))
    arc = trajectory/abs(trajectory).max()
    result, worst = {}, 0.
    for j, i in enumerate(ids):
        frame, d = directions(p[j], s[j], sent[j].astype(float))
        kernel = {k: complex(*v)*arc for k, v in d.items()}
        base = kernel["ring"]
        line = np.diff(r)
        kernel.update(frozen=0.*arc, reverse=complex(*d["ring"])*arc.conj(), negate=-base,
                      line=complex(*d["ring"])*line*np.linalg.norm(arc)/np.linalg.norm(line),
                      weak=.5*base, strong=2.*base)
        expected = sigma/4.*np.stack([kernel[k] for k in run.probe.ARMS])
        candidate = data["offsets"][:, j]
        worst = max(worst, float(np.max(abs(candidate[..., 0]+1.j*candidate[..., 1]-expected))),
                    float(np.max(abs(frame-data["frames"][:, j]))))
        result[int(i)] = candidate
    check(worst < 1.e-10, "Incorrect offset direction")
    return result, worst


def replay(env, initial: tuple, seed: int, actions: np.ndarray, continuous: bool = False) -> dict:
    """Never step a terminated DMC wrapper. An uninterrupted diagnostic uses a fresh reset."""
    q, v, goal = initial
    env.reset(seed=seed)
    env.set_state(q, v)
    env.set_target_qpos(goal)
    rows = []
    cm = patch.object(env.env.task, "get_termination", return_value=None) if continuous else nullcontext()
    with cm:
        end = False
        for t, a in enumerate(actions, 1):
            check(np.isfinite(a).all(), "Counterfactual action absent from the plan")
            for j in (1, 2):
                step = env.env.step(a.astype(env.action_spec_dtype))
                data = env.env.physics.data
                dist = float(abs(data.qpos-goal).max())
                end = not continuous and dist < .05
                check(end == step.last(), "Inconsistent official stopping rule")
                rows.append([dist, float(np.linalg.norm(data.qvel)), *data.ctrl.copy(), *data.qpos.copy()])
                if end:
                    break
            if end:
                break
    x = np.asarray(rows, dtype=float)
    ctrl = x[80:, 2:4]
    physical = ctrl.clip(-1., 1.)
    return dict(success=bool(end), stop=t, count=len(x), repeat=j, min=float(x[:, 0].min()),
                final=float(x[-1, 0]), speed=float(x[-1, 1]), controls=digest(actions[:t]),
                tail_energy=float(np.square(physical).sum()), saturation=int((abs(ctrl) >= 1.).sum()),
                slew=float(np.linalg.norm(np.diff(x[79:, 2:4].clip(-1., 1.), axis=0), axis=1).max(initial=0.)),
                trace=x)


def evaluate(env, initial: tuple, seed: int, nominal: np.ndarray, changes: np.ndarray | None,
             expected: dict) -> dict:
    base = replay(env, initial, seed, nominal)
    check((base["success"], base["stop"], base["repeat"]) ==
          (expected["success"], expected["steps"], expected["final_repeat"])
          and abs(expected["best_error"]-base["min"]) < 1.e-12 and
          abs(expected["final_error"]-base["final"]) < 1.e-12, "Baseline drift")
    direct = base.pop("trace")
    if base["stop"] <= 40:
        return dict(direct=base)
    check(changes is not None and np.isfinite(nominal).all() and nominal.shape == (50, 2),
          "Reconstruct complete plans before scoring late baseline hits")
    results = {}
    origin = None
    for h, method in enumerate(NAMES):
        plan = nominal.copy()
        correction = changes[h] if method != "clip_only" else np.zeros_like(changes[0])
        ask = plan[40:].astype(float)+correction
        change = np.any(correction != 0., axis=1) | (method == "clip_only")
        plan[40:][change] = ask[change].clip(-1., 1.)
        raw = replay(env, initial, seed, plan)
        reached = raw.pop("trace")
        check(np.array_equal(reached[:80], direct[:80]), "Earlier intervention")
        if not h:
            check(np.array_equal(reached, direct), "Changed factual path")
        full = replay(env, initial, seed, plan, continuous=True)
        continued = full.pop("trace")
        check(len(continued) == 100 and np.array_equal(reached, continued[:len(reached)]), "Holding altered prefix")
        if origin is None:
            origin = continued
        raw.update(clipped=int(((abs(ask) > 1.) & change[:, None]).sum()), planned=float((correction**2).sum()),
                   issued=digest(plan[40:raw["stop"]]), applied=digest(reached[80:, 2:4].clip(-1., 1.)),
                   actuator=continued[80:, 2:4].tolist(), end=full["final"], end_speed=full["speed"],
                   stable=bool((continued[-4:, 0] < .05).all()), at_target=bool(continued[-1, 0] < .05),
                   inside=int((continued[80:, 0] < .05).sum()), path=continued[80:, :2].tolist(),
                   peak=float(abs(continued[80:, 4:]-origin[80:, 4:]).max()))
        results[method] = raw
    return dict(direct=base, results=results)


def summarize(rows: list) -> dict:
    eligible = [r for r in rows if "results" in r]
    before = [int(r["direct"]["success"]) for r in rows]
    methods = {}
    for name in NAMES:
        decisions = [r["results"][name] for r in eligible]
        success = [int(r.get("results", {}).get(name, r["direct"])["success"]) for r in rows]
        diff = np.array(success)-before
        methods[name] = dict(success=sum(success), rescue=int((diff > 0).sum()), harmed=int((diff < 0).sum()),
                             by_weight=[int(diff[[r["weight"] == w for r in rows]].sum()) for w in TRAIN],
                             **{k: sum(r[k] for r in decisions) for k in ("at_target", "stable", "saturation", "clipped")},
                             **{k: float(np.mean([r[k] for r in decisions])) for k in
                                ("min", "final", "end", "speed", "end_speed", "tail_energy", "slew", "peak", "inside")})
    return dict(methods=methods, n=len(rows), eligible=len(eligible), late=sum(r["direct"]["success"] for r in eligible),
                axis_mean=float(np.mean([methods[k]["success"] for k in ("right", "left", "up", "down")])))


def main(verify: bool) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper

    prior, parent = read(run.OUTPUT), read(run.PARENT)
    check(prior["code"] == run.versions() and prior["methods"] == list(run.probe.ARMS), "Changed trial")
    sigma = np.array(prior["scale"])
    check(np.array_equal(run.statistics(), sigma), "Wrong scaling")
    rows, errors = [], {}
    env = ReacherDMControlWrapper(task="qpos_match", seed=11)
    try:
        check(env.action_repeat == 2 and env.env.task.qpos_threshold == .05, "Wrong environment")
        with h5py.File(run.files.DEFAULT_HOME/"datasets/reacher.h5") as f:
            for w in TRAIN:
                plan, errors[str(w)] = offsets(prior["records"][str(w)], w, sigma)
                path = run.FOLDER/f"dev-reacher-s{w}-e34031-direct.json"
                check(parent["inputs"]["file_sha256"][path.name] == run.files.sha256_file(path), "Direct drift")
                raw = read(path)
                sent = executed(raw)
                for slot, (ep, t) in enumerate(raw["starts"]):
                    pos = int(f["ep_offset"][ep])+t
                    initial = (f["qpos"][pos], f["qvel"][pos], f["qpos"][pos+25])
                    expected = parent["records"][str(w)]["physics"]["direct"][slot]
                    result = evaluate(env, initial, 11+slot, sent[:, slot], plan.get(slot), expected)
                    rows.append(dict(weight=w, source=ep, step=t, slot=slot, **result))
                print("Replayed Reacher terminal", w, flush=True)
    finally:
        env.close()
    check(len(rows) == 300 and len({r["source"] for r in rows}) == 100, "Incomplete development group")
    result = dict(code=run.files.sha256_file(Path(__file__)), protocol=run.files.sha256_file(PROTOCOL),
                  parent=run.files.sha256_file(run.OUTPUT), error=errors, rows=rows, summary=summarize(rows))
    run.files.save(OUTPUT, result, verify)
    print("Verified Reacher terminal", len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    main(p.parse_args().verify)
