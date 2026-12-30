"""Independently replay the E1 two-plan rotation in NumPy after evaluation.

Use the unmodified Direct plans and zero-update identity latent traces. Decode
the whole second solve including commands which might never be sent. Compare
with the transmitted prefix separately. The injected perturbation enters only
the diagnostic, after reconstruction.
"""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from pathlib import Path
import sys
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import audit, check, digest, executed, paired, read
from analysis.mqr_jepa_intact_features import inspect_identity, unpack
from experiments.mqr_jepa_intact_eval import sha256_file, write_json


def plan(blob: dict, call: dict) -> np.ndarray:
    """Verify the exact standardized tensor returned by the solver."""
    buf = zlib.decompress(base64.b64decode(blob["zlib_base64"], validate=True))
    check(blob["dtype"] == "<f4" and blob["shape"][:2] == [len(call["slots"]), 5], "Invalid plan")
    u = np.frombuffer(buf, dtype=np.float32).reshape(blob["shape"])
    check(digest(u) == call["plan_sha256"] == blob["sha256"] and
          [digest(row) for row in u] == call["per_slot_sha256"], "Plan digest mismatch")
    return u.reshape(len(u), 25, -1)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / max(1e-7, np.linalg.norm(x))


def _pair(a: np.ndarray, b: np.ndarray) -> tuple:
    x = _unit(a)
    orth = b - x.dot(b)*x
    orth -= x.dot(orth)*x
    return x, _unit(orth), bool(np.linalg.norm(a) > 1e-6 and
                               np.linalg.norm(orth) > 1e-6 + 1e-3*np.linalg.norm(b))


def summarize_path(z: np.ndarray, raw: np.ndarray, mode: str) -> tuple:
    """Explicit Givens updates in the plane of the current write and a fixed pole."""
    primitive_means = raw.reshape(5, 5, -1).mean(1)
    if mode == "transport_goal":
        return z[1] - z[0], primitive_means.sum(0)
    if mode in ("transport_endpoint", "transport_command"):
        return z[-1] - z[0], primitive_means.sum(0)
    scale = max(1e-6, np.linalg.norm(z[1]-z[0]))/np.sqrt(5.)
    dz = np.diff(z[[0, 2, 3, 4, 5, 6]], axis=0)
    command = primitive_means / np.sqrt(raw.shape[-1])
    writes = np.column_stack((dz/scale, command))
    h, pole = np.zeros(writes.shape[1]), 1.
    for i in ([0, 2, 1, 3, 4] if mode == "transport_swap" else range(5)):
        radius = np.linalg.norm(writes[i])
        axis = writes[i] / max(1e-10, radius)
        theta = np.pi/10 * min(1., radius)
        if mode == "transport_sum":
            h += axis*np.sin(theta)
        else:
            along = h.dot(axis)
            rotation = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
            rotated, pole = rotation @ np.array([along, pole])
            h += axis*(rotated-along)
    return h[:z.shape[1]], h[z.shape[1]:]


def reconstruct(first: np.ndarray, second: np.ndarray, a: np.ndarray, b: np.ndarray, config: dict) -> tuple:
    """Recover the calibration and rotated raw [25,A] commands for one active slot."""
    kind = config["mode"]
    x1, u1 = summarize_path(first, a, kind)
    x2, u2 = summarize_path(second, b, kind)
    if kind == "transport_goal":
        x2 = first[1] - second[0]
    u, v, valid = _pair(u1, u2)
    if kind == "transport_command":
        lateral = v.dot(u2)
        forward = max(.5*np.linalg.norm(u1), u.dot(u1-u2))
    else:
        x, y, ok = _pair(x1, x2)
        ref = first[1] if kind == "transport_goal" else first[-1]
        n = np.linalg.norm(ref-first[0])
        valid = valid and ok and bool(n > 1e-6)
        lateral = y.dot(ref-second[0])
        forward = max(.5*n, x.dot(second[0]-first[0]))
    limit = config["max_angle"]
    theta = np.clip(np.arctan2(lateral, forward), -limit, limit)*config["gain"] if valid else 0.
    if kind == "transport_reverse":
        theta = -theta
    if abs(theta) <= 1e-6:
        theta = 0.
    axes = np.column_stack((u, v))
    rotor = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    matrix = np.eye(a.shape[1]) + axes @ (rotor - np.eye(2)) @ axes.T
    return valid, theta, b @ matrix.T, np.arctan2(matrix[1, 0], matrix[0, 0]) if len(u) == 2 else None


def draw(base: dict, identity: dict, other: dict) -> dict:
    panel = inspect_identity(base, identity)
    counts = paired(base, other)
    check(counts["replanned"] == panel["replanned"], "Changed live slots")
    out = {"counts": counts, "replanned": counts["replanned"], "accepted": 0,
           "angles_deg": [], "max_action_error": None}
    t = other["trace"]
    scale = np.asarray(t["primitive_mean_scale"], dtype=np.float64)
    check(digest(scale) == t["action_statistics_sha256"], "Different normalizer")
    mean, std = scale
    prior = identity["trace"]
    all_first = plan(prior["initial_blocks"], prior["solver_calls"][0])
    sent = executed(other)
    for i, steps in enumerate(t["live_steps"]):
        length = min(steps, 25)
        check(np.allclose(sent[:length, i], all_first[i, :length]*std + mean, rtol=3e-6, atol=2e-6),
              "Transmitted commands differ from the first plan")
    if not counts["replanned"]:
        return out
    info = t["plans"][1]
    slots = info["slots"]
    n = len(slots)
    x = unpack(prior["identity_latents"][0], base["n_eval"])[slots]
    y = unpack(prior["identity_latents"][1], n)
    first = all_first[slots]
    direct = plan(info["unmodified_plan"], prior["solver_calls"][1])
    final = plan(info["final_plan"], t["solver_calls"][1])
    axes = info["transport_axes"]
    check(np.array_equal(direct[:, :, axes:], final[:, :, axes:]), "Yaw or gripper changed")
    raw = [(u*std+mean)[:, :, :axes] for u in [first, direct, final]]
    errors = []
    for j, i in enumerate(slots):
        length = t["live_steps"][i]-25
        check(np.allclose(sent[25:25+length, i], final[j, :length]*std + mean, rtol=3e-6, atol=2e-6),
              "Transmitted actions differ from the solver output")
        valid, theta, applied, orientation = reconstruct(x[j], y[j], raw[0][j], raw[1][j], other["adapter"])
        check(valid == info["accepted"][j] and abs(theta-info["rotation_angle"][j]) < 1e-4,
              "Rotation or rejection does not reproduce")
        if not valid or not theta:
            check(np.array_equal(final[j], direct[j]), "Idle update changed command bytes")
        errors.append(float(np.abs(applied-raw[2][j]).max()))
        check(np.allclose(applied, raw[2][j], rtol=1e-4, atol=1e-4), "Wrong physical correction")
        out["accepted"] += int(valid)
        if orientation is not None:
            check(abs(orientation-info["signed_primitive_rotation"][j]) < 1e-4, "Wrong orientation")
            out["angles_deg"].append(float(np.rad2deg(orientation)))
        else:
            out["angles_deg"].append(float(abs(np.rad2deg(theta))))
    out["max_action_error"] = max(errors)
    return out


def summarize(rows: list[dict], actuator: str, axes: int) -> dict:
    angles = np.array([v for row in rows for v in row["angles_deg"]])
    result = {"replanned": len(angles), "accepted": sum(r["accepted"] for r in rows),
              "axes": axes, "signed": axes == 2}
    if not len(angles):
        return result
    result.update(mean_abs_deg=float(np.mean(abs(angles))), median_deg=float(np.median(angles)),
                  above_5deg=int((np.abs(angles) > 5.).sum()))
    if "cw" in actuator:
        optimal = int(actuator[-2:]) * (1 if actuator.startswith("cw") else -1)
        result.update(ideal_inverse_deg=optimal, mae_deg=float(np.mean(abs(angles-optimal))),
                      correct_direction=int((angles * optimal > 0).sum()),
                      closer_than_zero=int((abs(angles-optimal) < abs(optimal)).sum()))
    return result


def collect(folder: Path, home: Path | None = None) -> dict:
    design = audit(folder, home)
    check(design == read(folder/"summary.json"), "Unverified paired evaluation")
    groups = defaultdict(dict)
    for path in sorted(folder.glob("*-s*-e*-transport_*.json")):
        r = read(path)
        key = path.stem.removesuffix("-"+r["mode"])
        groups[r["task"], r["mode"]][key] = draw(read(folder/(key+"-direct.json")),
                                                 read(folder/(key+"-identity.json")), r)
    modes = [k for k in design["comparisons"] if k.startswith("transport_")]
    check(len(modes) > 0 and sum(map(len, groups.values())) == len(modes)*design["n_cells"],
          "Incomplete transport panel")
    return {"script_sha256": sha256_file(Path(__file__)), "summary_sha256": sha256_file(folder/"summary.json"),
            "actuator": design["actuator"],
            "groups": {task+"-"+mode: {"by_draw": block,
                                       "angles": summarize(list(block.values()), design["actuator"],
                                                           3 if task == "cube" else 2)}
                       for (task, mode), block in groups.items()}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--home", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    path = args.folder/"transport_replay.json"
    data = collect(args.folder, args.home)
    if path.exists() or args.verify:
        check(read(path) == data, "Transport replay changed")
    else:
        write_json(path, data)
    for k, v in data["groups"].items():
        print(k, v["angles"])


if __name__ == "__main__":
    main()
