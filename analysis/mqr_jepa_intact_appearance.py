"""Development PushT appearance control, using only bit-matched E1 image inputs.

The movement of a chromatically distinct image region and one aggregate
command yield a planar similarity estimate. This extra geometric estimator
can work even without a memory mechanism. Report it separately.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, executed, read
from analysis.mqr_jepa_intact_recovery import Inputs, draws, initial_states, progress, score, verify_controls
from analysis.mqr_jepa_intact_replan import axis
from experiments import mqr_jepa_intact_eval as e1

MODES = ("image", "ring", "swap", "sum", "last", "observed", "reverse",
         "no_forecast_gate", "no_progress_gate", "no_gate")


def images_at_decision(row: dict, home: Path) -> dict[int, tuple]:
    """Rerender t=25 and verify initial and replan tensors against the actual solver."""
    import h5py
    import hdf5plugin  # noqa: F401
    from stable_worldmodel.envs.pusht.env import PushT
    import eval as upstream

    check(Path(upstream.__file__).resolve() == e1.REFERENCE/"eval.py", "Wrong image transform")
    check(row["split"] == "dev" and row["task"] == "pusht" and row["actuator"] == "nominal",
          "Development only")
    data = initial_states(row, home)
    calls = row["trace"]["solver_calls"]
    if len(calls) == 1:
        return {}
    ids = calls[1]["slots"]
    actions = executed(row)[:25]
    with h5py.File(home/"datasets/pusht_expert_train.h5") as f:
        off = f["ep_offset"][:]
        starts = [int(off[i])+t for i,t in row["starts"]]
        first, target = [np.stack([f["pixels"][i+d] for i in starts]) for d in (0,25)]
    current = []
    for i in ids:
        env = PushT()
        try:
            env.reset(seed=row["eval_seed"]+i)
            env._set_state(data[i][0])
            env._set_goal_state(data[i][1])
            for a in actions[:,i]:
                _, _, term, trunc, _ = env.step(a)
                check(not term and not trunc, "Different active prefix")
            current.append(env.render())
        finally:
            env.close()
    current = np.stack(current)
    transform = upstream.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))
    processor = upstream.swm.policy.BasePolicy(transform={"pixels":transform})
    for x, name, t in ((first, "pixels", 0), (target, "goal", 0),
                       (current, "pixels", 1), (target[ids], "goal", 1)):
        observed = processor._prepare_info({"pixels":x[:, None]})["pixels"]
        check(e1.array_digest(observed) == calls[t]["inputs"][name], "Image input changed")
    return {i:(first[i], current[j], target[i]) for j,i in enumerate(ids)}


def moments(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return three relative centroids and channel contrasts, no preselected hue."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("Expected uint8 [H,W,3]")
    x = rgb.astype(np.float64)/255.
    weight = np.maximum(x - np.maximum(x[:,:,[2,0,1]], x[:,:,[1,2,0]]), 0.)**4
    mass = weight.sum((0,1))
    a, b = weight.sum(0).T @ np.arange(x.shape[1]), weight.sum(1).T @ np.arange(x.shape[0])
    pos = np.stack([a,b], axis=1) / (max(x.shape[:2])*np.maximum(mass[:, None], 1e-10))
    return pos, weight.max((0, 1))


def measured_direction(features: tuple, a: np.ndarray) -> dict:
    """Identify the 2-D rotation and scale using the first observed displacement only."""
    pos, strength = (np.stack(v) for v in zip(*features))
    displacement = pos[1]-pos[0]
    quality = np.linalg.norm(displacement, axis=1) * strength.min(0)
    k = int(np.argmax(quality))
    signal = displacement[k]
    remain = pos[2,k]-pos[1,k]
    accumulated = a.sum(0)
    norm2 = float(signal @ signal)
    c, s = signal @ remain, signal[0]*remain[1] - signal[1]*remain[0]
    response = (c*accumulated + s*np.array([-accumulated[1], accumulated[0]])) / max(norm2*len(a), 1e-12)
    limit = float(np.sqrt((a*a).sum(1).mean()))
    target = response*min(1., limit/max(np.linalg.norm(response), 1e-10))
    valid = bool(quality[k] > 1e-6 and norm2 > 1e-8 and np.linalg.norm(accumulated) > 1e-6)
    return {"channel":k, "reliable":valid, "source":signal.tolist(), "remaining":remain.tolist(),
            "excitation":accumulated.tolist(), "target":target.tolist(), "limit":limit,
            "quality":quality.tolist()}


def control(x: Inputs, measurement: dict, mode: str, gain: float) -> tuple[np.ndarray, dict]:
    check(mode in MODES and 0 <= gain <= 1, "Unexpected appearance control")
    actual, predicted = progress(x)
    active = bool(measurement["reliable"] and (actual or mode in ("no_progress_gate", "no_gate"))
                  and (predicted or mode in ("no_forecast_gate", "no_gate")))
    strength = gain
    if mode in ("ring", "sum", "swap", "last", "observed"):
        if mode == "observed":
            h = x.second[0]-x.first[0]
        elif mode == "last":
            h = x.first[-1]-x.first[-2]
        else:
            h = axis(x.first, "replan_"+mode)
        r = x.second[1]-x.second[0]
        width = np.linalg.norm(h)*np.linalg.norm(r)
        strength *= float(.5 * (1.-np.clip(h@r/width, -1., 1.))) if width > 1e-10 else 0.
    active = active and strength > 0.
    proposal = np.asarray(measurement["target"]) * (-1. if mode == "reverse" else 1.)
    commands = (1.-strength)*x.b + strength*proposal if active else x.b.copy()
    return commands, {"active":active, "strength":strength, "actual_stall":actual, "projected_stall":predicted}


def report(folder: Path, home: Path) -> dict:
    result = {}
    for key, base, anchor, data in draws(folder, home):
        views = images_at_decision(base, home)
        check(list(views) == list(data), "Unexpected pairing")
        sensor = {i:measured_direction(tuple(moments(rgb) for rgb in arrays), data[i].a)
                  for i,arrays in views.items()}
        proposed = {f"{mode}_{gain}":{i:control(x, sensor[i], mode, gain) for i,x in data.items()}
                    for mode in MODES for gain in (.5, 1.)}
        verify_controls(home, base, anchor, data)
        evaluated = {name:score(home, base, rows) for name,rows in proposed.items()}
        result[key] = {"slots":{str(i):v for i,v in sensor.items()}, "arms":evaluated,
                       "rgb":{str(i):[digest(u) for u in v] for i,v in views.items()}}
        for name,item in evaluated.items():
            print(key, name, item["active"], item["exposed_successes"], item["adapted"],
                  item["rescued"], item["harmed"], flush=True)
    return {"scope":"development_appearance_probe", "draws":result,
            "summary_sha256":e1.sha256_file(folder/"summary.json"),
            "sources":{p.name:e1.sha256_file(p) for p in (
                Path(__file__), ROOT/"analysis/mqr_jepa_intact_recovery.py",
                ROOT/"analysis/mqr_jepa_intact_replan.py", ROOT/"experiments/mqr_jepa_intact_reset.py")}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--home", type=Path, default=e1.DEFAULT_HOME)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    out = args.folder/"appearance_screen.json"
    result = report(args.folder, args.home)
    if args.verify or out.exists():
        check(read(out) == result, "Different visual control replay")
    else:
        e1.write_json(out, result)


if __name__ == "__main__":
    main()
