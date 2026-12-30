"""Check learned action frames independently from the frozen E1 controller.

Rebuild a frame from the recorded zero-intervention predictions and raw
commands, then reproduce each slot's secant coefficient, bounded correction
and motor input. The orthogonal reference uses explicit 2D Givens matrices.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import audit, check, digest, executed, paired, read
from analysis.mqr_jepa_intact_features import inspect_identity, unpack
from analysis.mqr_jepa_intact_transport import plan
from experiments.mqr_jepa_intact_eval import sha256_file, write_json


def reconstruct_path(z: np.ndarray, raw: np.ndarray, config: dict,
                     initial: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Return the transported basis and the cumulative imagined path length."""
    check(z.ndim == 2 and len(z) == 7 and raw.shape in ((25, 2), (25, 3)), "Wrong replay shapes")
    d, a = z.shape[1], raw.shape[1]
    mode = config["mode"]
    fresh = initial is None or mode in ("frame_reset", "frame_stateless")
    frame = np.eye(d+a, a, k=-d) if fresh else initial.copy()
    changes = np.diff(z[[0, 2, 3, 4, 5, 6]].astype(np.float64), axis=0)
    means = raw.astype(np.float64).reshape(5, 5, a).mean(1)
    keep = {"frame_sum": 1., "frame_ema": 1.-config["step"], "frame_last": 0.}
    swap = mode == "frame_swap" or (initial is None and mode == "frame_first_swap") or (
        initial is not None and mode == "frame_second_swap")
    for i in ([0, 2, 1, 3, 4] if swap else range(5)):
        command, key = means[i], changes[i]
        if min(np.linalg.norm(command), np.linalg.norm(key)) <= 1e-6:
            continue
        x = command / np.linalg.norm(command)
        y = np.r_[key / np.linalg.norm(key), np.zeros(a)]
        if mode in keep:
            frame = keep[mode] * frame + np.outer(y, x)
            continue
        u = frame @ x
        u /= np.linalg.norm(u)
        v = y-u.dot(y)*u
        if np.linalg.norm(v) <= 1e-6:
            continue
        angle = np.arctan2(np.linalg.norm(v), u.dot(y))*config["step"]
        plane = np.column_stack((u, v/np.linalg.norm(v)))
        rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        frame += plane @ ((rot - np.eye(2)) @ (plane.T @ frame))
    if mode not in keep:
        check(np.allclose(frame.T @ frame, np.eye(a), atol=5e-12, rtol=0), "Reference frame drift")
    return frame, float(np.linalg.norm(changes, axis=1).sum())


def reconstruct(first: np.ndarray, second: np.ndarray, a: np.ndarray, b: np.ndarray, config: dict) -> dict:
    """Recompute cue-conditioned correction for one original environment."""
    frame, _ = reconstruct_path(first, a, config)
    frame, length = reconstruct_path(second, b, config, frame)
    x, y = first[-1]-first[0], second[-1]-second[0]
    limit = config["secant_limit"]
    k = np.clip(x.dot(y)/x.dot(x), -limit, limit) if np.linalg.norm(x) > 1e-5 else 0.
    if config["mode"] in ("frame_no_feedback", "frame_stateless"):
        k = 0.
    err = k*(first[-1]-second[0])
    if config["mode"] != "frame_no_terminal":
        err = err + second[1]-second[-1]
    visible = frame[:len(x)]
    scale = np.linalg.norm(visible)
    update = np.zeros(a.shape[1])
    if scale > 1e-6 and length > 1e-6:
        update = config["gain"] * (visible.T @ err) / (scale * (length+np.linalg.norm(err)))
        size = np.linalg.norm(update)
        if size <= 1e-6:
            update[:] = 0.
        elif size > config["max_relative"]:
            update *= config["max_relative"]/size
    if config["mode"] == "frame_reverse":
        update = -update
    return {"secant_coefficient": float(k), "frame_visible_norm": float(scale),
            "corrected_gap": float(np.linalg.norm(err)), "frame_correction": update,
            "corrected_plan": b + np.linalg.norm(b, axis=1, keepdims=True)*update}


def draw(base: dict, identity: dict, other: dict) -> dict:
    """Verify both full plans and the prefix actually executed in each environment."""
    panel = inspect_identity(base, identity)
    counts = paired(base, other)
    check(counts["replanned"] == panel["replanned"], "Changed survivor set")
    trace, source = other["trace"], identity["trace"]
    axes = 3 if other["task"] == "cube" else 2
    scale = np.asarray(trace["primitive_mean_scale"], dtype=np.float64)
    check(digest(scale) == trace["action_statistics_sha256"], "Different action units")
    mu, std = scale
    cfg = other["adapter"]
    sent = executed(other)
    first = plan(source["initial_blocks"], source["solver_calls"][0])
    for i, length in enumerate(trace["live_steps"]):
        n = min(length, 25)
        check(np.allclose(sent[:n, i], first[i, :n]*std+mu, rtol=3e-6, atol=2e-6),
              "First motor plan not executed")
    out = {"counts": counts, "relative": [], "max_action_error": None}
    if not counts["replanned"]:
        return out
    info = trace["plans"][1]
    slots = info["slots"]
    z = unpack(source["identity_latents"][0], base["n_eval"])
    z2 = unpack(source["identity_latents"][1], len(slots))
    direct = plan(info["unmodified_plan"], source["solver_calls"][1])
    final = plan(info["final_plan"], trace["solver_calls"][1])
    check(np.array_equal(direct[:, :, axes:], final[:, :, axes:]), "Non-translational axes changed")
    raw1, raw2, raw3 = [(b*std+mu)[:, :, :axes] for b in (first, direct, final)]
    errors = []
    for j, i in enumerate(slots):
        length = trace["live_steps"][i]-25
        check(np.allclose(sent[25:25+length, i], final[j, :length]*std+mu, rtol=3e-6, atol=2e-6),
              "Second motor plan not executed")
        ref = reconstruct(z[i], z2[j], raw1[i], raw2[j], cfg)
        for key in ("frame_correction", "secant_coefficient", "frame_visible_norm", "corrected_gap"):
            check(np.allclose(ref[key], info[key][j], rtol=8e-5, atol=8e-6), "Replay mismatch in "+key)
        difference = np.linalg.norm(raw3[j]-raw2[j], axis=1)
        check(np.all(difference <= cfg["max_relative"]*np.linalg.norm(raw2[j], axis=1)+3e-6),
              "Excessive primitive correction")
        if not np.any(info["frame_correction"][j]):
            check(np.array_equal(final[j], direct[j]), "Inactive command changed")
        errors.append(float(np.abs(raw3[j]-ref["corrected_plan"]).max()))
        check(np.allclose(raw3[j], ref["corrected_plan"], rtol=8e-5, atol=8e-6), "Plan replay failed")
        out["relative"].append(float(np.linalg.norm(ref["frame_correction"])))
    out["max_action_error"] = max(errors)
    return out


def collect(folder: Path, home: Path | None = None) -> dict:
    """Evaluate every frame mode, retaining unsuccessful and inactive episodes."""
    design = audit(folder, home)
    check(design == read(folder/"summary.json"), "Verify plans and input parity first")
    by_mode = defaultdict(dict)
    for path in sorted(folder.glob("*-s*-e*-frame_*.json")):
        row = read(path)
        key = path.stem.removesuffix("-"+row["mode"])
        by_mode[row["mode"]][key] = draw(read(folder/(key+"-direct.json")),
                                         read(folder/(key+"-identity.json")), row)
    modes = [x for x in design["comparisons"] if x.startswith("frame_")]
    check(modes and sorted(by_mode) == modes and all(len(v) == design["n_cells"] for v in by_mode.values()),
          "Incomplete frame audit")
    return {"script_sha256": sha256_file(Path(__file__)), "summary_sha256": sha256_file(folder/"summary.json"),
            "by_mode": dict(by_mode)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--home", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = collect(args.folder, args.home)
    path = args.folder/"frame_replay.json"
    if args.verify or path.exists():
        check(read(path) == data, "Frame replay changed")
    else:
        write_json(path, data)
    for mode, rows in data["by_mode"].items():
        errors = [r["max_action_error"] for r in rows.values() if r["max_action_error"] is not None]
        print(mode, "max absolute plan error", max(errors, default=None))


if __name__ == "__main__":
    main()
