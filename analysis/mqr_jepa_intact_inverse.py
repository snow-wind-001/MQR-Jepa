"""Independently reconstruct the rank-one motor update and its commanded prefix."""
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
from analysis.mqr_jepa_intact_frame import reconstruct_path
from analysis.mqr_jepa_intact_transport import plan
from experiments.mqr_jepa_intact_eval import sha256_file, write_json


def operator(z: np.ndarray, u: np.ndarray, observed: np.ndarray, cfg: dict) -> tuple:
    """Rebuild a [2,2] or [3,3] correction via explicit planes and an SVD."""
    name = cfg["mode"]
    axes = u.shape[1]
    first = z[0]
    x = z[1 if name == "inverse_goal" else -1] - first
    y = observed - first
    norm = np.linalg.norm
    energy = x @ x
    valid = energy > 1e-10
    if name in {"inverse_command", "inverse_scalar", "inverse_goal"}:
        p, q = x, y
    else:
        key = {"inverse_swap": "frame_swap", "inverse_sum": "frame_sum",
               "inverse_last": "frame_last"}.get(name, "frame_ring")
        frame, _ = reconstruct_path(z, u, {"mode": key, "step": cfg["step"]})
        basis = frame[:len(first)]
        valid = valid and norm(basis) > 1e-6
        basis /= max(norm(basis), 1e-6)
        p, q = x @ basis, y @ basis
    power = p @ p
    fraction = power / max(energy, 1e-12)
    valid = valid and power > 1e-12 and fraction >= cfg["min_fraction"]
    amount = cfg["gain"]/max(power + cfg["ridge"]*energy, 1e-12)
    scalar = (power-q@p)*amount
    eye = np.eye(axes)
    if name in {"inverse_scalar", "inverse_isotropic"}:
        change = eye * scalar
    elif name in {"inverse_command", "inverse_goal"}:
        axis = u.mean(0)
        valid = valid and norm(axis) > 1e-6
        change = scalar*np.outer(axis, axis)/max(axis @ axis, 1e-12)
    else:
        projection = np.outer(p, p) / max(power, 1e-12)
        change = amount*(np.outer(p, p)-np.outer(q, p))
        if name == "inverse_parallel":
            change = projection @ change
        elif name == "inverse_cross":
            change = (eye-projection) @ change
        elif name == "inverse_reverse":
            change *= -1.
    spectral = norm(change, 2)
    bound = cfg["max_relative"]
    limited = bool(valid and spectral > bound)
    if not valid:
        change[:] = 0.
    elif limited:
        change *= bound/spectral
    return change, {"spectral": float(norm(change, 2)), "limited": limited, "eligible": bool(valid),
                    "projection_fraction": float(fraction)}


def command_change(first: np.ndarray, second: np.ndarray) -> dict:
    """Angles ignore negligible vectors. Units are physical before possible environment clipping."""
    check(first.shape == second.shape and len(first), "Need two nonempty motor prefixes")
    orig, final = (np.linalg.norm(v, axis=1) for v in (first, second))
    ok = (orig > 1e-6) & (final > 1e-6)
    if not ok.any():
        return {"n": 0, "mean_scale": None, "mean_degrees": None, "max_degrees": None}
    a, b = first[ok] / orig[ok, None], second[ok] / final[ok, None]
    angle = 2*np.degrees(np.arcsin(np.clip(.5*np.linalg.norm(a-b, axis=1), 0., 1.)))
    return {"n": int(ok.sum()), "mean_scale": float((final[ok]/orig[ok]).mean()),
            "mean_degrees": float(angle.mean()), "max_degrees": float(angle.max())}


def draw(base: dict, identity: dict, other: dict) -> dict:
    paired_counts = paired(base, other)
    check(paired_counts["replanned"] == inspect_identity(base, identity)["replanned"], "Wrong slot mapping")
    cfg = other["adapter"]
    paths = ("mqr/jepa/intact_inverse.py", "experiments/mqr_jepa_intact_inverse.py")
    check(cfg["sources"] == {k: sha256_file(ROOT/k) for k in paths}, "Changed correction source")
    trace, source = other["trace"], identity["trace"]
    plans = trace["plans"]
    axes = 3 if other["task"] == "cube" else 2
    check([p["unmodified_plan_sha256"] for p in plans] ==
          [call["plan_sha256"] for call in source["solver_calls"]], "Original plans changed")
    if cfg["mode"] not in ("inverse_sum", "inverse_last"):
        check(max(p["max_inverse_gram_error"] for p in plans) < 1e-5, "First frame lost orthogonality")
    scale = np.array(trace["primitive_mean_scale"])
    check(digest(scale) == trace["action_statistics_sha256"], "Changed physical units")
    mu, std = scale
    sent = executed(other)
    first = plan(source["initial_blocks"], source["solver_calls"][0])
    raw = first*std + mu
    for i, length in enumerate(trace["live_steps"]):
        t = min(length, 25)
        check(np.allclose(sent[:t, i], raw[i, :t], rtol=3e-6, atol=2e-6), "Changed first-plan command")
    out = {"counts": paired_counts, "slots": [], "max_action_error": None, "max_operator_error": None}
    if len(plans) == 1:
        return out
    info = plans[1]
    slots = info["slots"]
    z = unpack(source["identity_latents"][0], base["n_eval"])
    actual = unpack(source["identity_latents"][1], len(slots))[:, 0]
    check(info["correction_bytes"] == len(slots)*axes**2*4, "Correction storage mismatch")
    check(info["uses_frame"] is (cfg["mode"] not in ("inverse_command", "inverse_goal", "inverse_scalar"))
          and info["uses_forecast"] is (cfg["mode"] != "inverse_goal"), "Wrong response evidence")
    direct = plan(info["unmodified_plan"], source["solver_calls"][1])
    final = plan(info["final_plan"], trace["solver_calls"][1])
    check(np.array_equal(direct[:, :, axes:], final[:, :, axes:]), "Changed inactive axes")
    factual = (direct*std+mu)[:, :, :axes]
    result = (final*std+mu)[:, :, :axes]
    matrices = np.asarray(info["response_matrix"])
    check(matrices.shape == (len(slots), axes, axes)
          and info["nonzero_updates"] == int(np.any(matrices != 0, axis=(1, 2)).sum()), "Invalid updates")
    errors, matrix_errors = [], []
    for j, slot in enumerate(slots):
        op, metrics = operator(z[slot], raw[slot, :, :axes], actual[j], cfg)
        observed = matrices[j]
        for key in ("limited", "eligible"):
            check(info[key][j] is metrics[key], "Different operator test: "+key)
        for key in ("spectral", "projection_fraction"):
            check(np.isclose(info[key][j], metrics[key], rtol=8e-5, atol=8e-6), "Operator scalar: "+key)
        check(np.allclose(observed, op, rtol=8e-5, atol=8e-6), "Response matrix differs")
        check(np.linalg.norm(observed, 2) <= cfg["max_relative"]+2e-6, "Unbounded intervention")
        matrix_errors.append(float(np.abs(observed-op).max()))
        expected = factual[j] @ (np.eye(axes)+op).T
        check(np.allclose(expected, result[j], rtol=8e-5, atol=8e-6), "Reconstructed motor commands differ")
        errors.append(float(np.abs(expected-result[j]).max()))
        if not np.any(observed):
            check(np.array_equal(direct[j], final[j]), "Inactive operator altered commands")
        t = trace["live_steps"][slot]-25
        check(np.allclose(sent[25:25+t, slot], final[j, :t]*std+mu, rtol=3e-6, atol=2e-6),
              "Wrong motor commands delivered")
        out["slots"].append({"slot": slot, **metrics, **command_change(factual[j, :t], result[j, :t])})
    out.update(max_action_error=max(errors), max_operator_error=max(matrix_errors))
    return out


def collect(folder: Path, home: Path | None = None) -> dict:
    summary = audit(folder, home)
    check(summary == read(folder/"summary.json"), "Complete the paired evaluation audit first")
    reports = defaultdict(dict)
    for path in sorted(folder.glob("*-s*-e*-inverse_*.json")):
        r = read(path)
        key = path.stem.removesuffix("-"+r["mode"])
        reports[r["mode"]][key] = draw(read(folder/f"{key}-direct.json"), read(folder/f"{key}-identity.json"), r)
    expected = sorted(m for m in summary["comparisons"] if m.startswith("inverse_"))
    check(len(expected) and sorted(reports) == expected and all(
        len(v) == summary["n_cells"] for v in reports.values()), "Incomplete inverse replay")
    return {"by_mode": dict(reports), "script_sha256": sha256_file(Path(__file__)),
            "summary_sha256": sha256_file(folder/"summary.json")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--home", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    report = collect(args.folder, args.home)
    path = args.folder/"inverse_replay.json"
    if args.verify or path.exists():
        check(read(path) == report, "Different response reconstruction")
    else:
        write_json(path, report)
    for mode, results in report["by_mode"].items():
        slots = [s for r in results.values() for s in r["slots"]]
        print(mode, "replans", len(slots), "limited", sum(s["limited"] for s in slots),
              "angle > 5 degrees", sum((s["max_degrees"] or 0.) > 5 for s in slots),
              "max action error", max(r["max_action_error"] or 0. for r in results.values()))


if __name__ == "__main__":
    main()
