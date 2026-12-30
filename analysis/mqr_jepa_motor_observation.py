"""Verify blind motor channels by explicit convolution and independent native replay."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_patch_control as test
from analysis.mqr_jepa_intact_audit import check, digest
from experiments import mqr_jepa_motor_observation as run


def response(x: np.ndarray, name: str) -> np.ndarray:
    """Convolution over the whole command history with a real two-axis output map."""
    if name == "A":
        return x.copy()
    if name in ("B", "C"):
        a = .35 if name == "B" else .82
        # Separate complex rotation instead of calling the controller-side matrix code.
        phase = .85 * np.exp(1j * np.pi / 12.)
        y = (x[..., 0].astype(float) + 1j*x[..., 1].astype(float)) * phase
        drive = np.stack([y.real, y.imag], axis=-1)
    else:
        check(name == "D", "Unregistered transfer")
        a = .6
        u, v = x.astype(float).transpose(2, 0, 1)
        drive = np.stack((1.12*u + .08*v, -.18*u + .72*v), axis=2)
    t = np.arange(x.shape[1])
    kernel = (1.-a) * a**(t[:, None]-t[None, :]).clip(min=0)
    return (np.tril(kernel) @ drive).astype(np.float32)


def inspect(key: str, meta: dict, runtime: tuple, archive, pool, cache: Path, case: dict) -> dict:
    model, processor, net, scale = runtime
    direct = run.physical.baseline(key, meta)
    check(case["starts"] == direct["starts"] and set(case["channels"]) == set(run.CHANNELS),
          "Incorrect draw or channel")
    source = run.restricted.selected(archive, case["starts"])
    x, goal, private, history = test.replay.reconstruct(source, case["starts"])
    stats, limit = run.base.checked_input(direct, scale, history)
    check(np.array_equal(stats, case["scale"]) and case["limit"] == limit, "Unit mismatch")
    first = run.fit.retrieve(cache / "initial.npz", case["first"])
    request, err = test.vision.verify(model, processor, scale, x, goal, history, case["call"],
                                     first, net.readers, run.old.STAGES)
    initial = first["cls_late"][:, 0]
    coeff = run.base.motion.inputs()["coefficients"]
    gaps = {}
    for name, entry in case["channels"].items():
        folder = cache / name
        calls = entry["calls"]
        live = run.fit.retrieve(folder / "live.npz", entry["live"])
        inputs = run.fit.retrieve(folder / "observed.npz", entry["public"])
        slots = live["slots"]
        check(calls[0] == case["call"] and len(calls) == 1 + bool(len(slots))
              and set(entry["arms"]) == {"direct", "late"}, "Unexpected solve")
        check(set(inputs) == {"first", "prior", "slots", "delta", "valid", "direct", "late"}
              and np.array_equal(inputs["first"], request) and np.array_equal(inputs["prior"], history[:, -1])
              and np.array_equal(inputs["slots"], slots), "Input leak or different history")
        applied = response(request, name)
        earlier, movement, moment = None, 0., err
        for arm in ("direct", "late"):
            result = run.fit.retrieve(folder / (arm + ".npz"), entry["arms"][arm])
            plan = inputs[arm]
            joined = np.concatenate((request[slots], plan), 1)
            executed = response(joined, name)
            check(np.array_equal(executed[:, :25], applied[slots])
                  and np.array_equal(executed[:, 25:], result["plan"]), "Changed actuator response")
            images, _ = test.delivery(private, meta["draw"], pool, applied, live, result)
            if earlier is None:
                earlier = images
            check(np.array_equal(earlier, images), "Suffix affected the observation")
            if name == "A":
                old = run.historical(key)["arms"]["frozen" if arm == "direct" else "frozen_late"]
                check(old == entry["arms"][arm], "Changed nominal trajectory")
        if len(slots):
            previous = request[slots, -5:].copy()
            nominal, gap = test.vision.verify(model, processor, scale, earlier, goal[slots], previous,
                                             calls[1], live, net.readers, run.old.STAGES)
            moment = max(moment, gap)
            check(np.array_equal(nominal, inputs["direct"]), "Different live actor")
            movement, _ = test.validate_plan(live, "late", previous, nominal, inputs["late"], coeff, {}, limit)
            after = live["cls_late"][:, 0]
            valid = (initial[slots, 7] > 0) & (after[:, 7] > 0)
            observation = after[:, :2] - initial[slots, :2]
            observation[~valid] = 0.
            check(np.array_equal(valid, inputs["valid"]) and np.array_equal(observation, inputs["delta"]),
                  "Noncausal measurement")
        else:
            check(all(len(inputs[k]) == 0 for k in ("direct", "late", "valid", "delta")), "Ghost observation")
        gaps[name] = dict(moment=moment, ramp=movement, applied=digest(applied))
    return gaps


if __name__ == "__main__":
    run.execute(run.options(), inspect)
