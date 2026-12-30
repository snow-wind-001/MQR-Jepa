"""Paired PushT development forks of the 25 remaining physical commands.

Action computation consumes two archived latent traces, a nominal plan and
the scaler. Physical initials, outcomes and delivery times only enter scoring.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_visual_rescues as measured
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, executed, paired, read
from analysis.mqr_jepa_intact_features import unpack
from analysis.mqr_jepa_intact_guarded import inverse_transform
from analysis.mqr_jepa_intact_recovery import initial_states, simulate
from analysis.mqr_jepa_intact_replan import axis
from experiments.mqr_jepa_intact_eval import DEFAULT_HOME, sha256_file, write_json
from mqr.jepa import intact_blocks as policy


def reference(first: np.ndarray, second: np.ndarray, mode: str, keep: int) -> tuple:
    """Single-row check using explicit planes and augmented least squares."""
    d = np.diff(second[[0, 2, 3, 4, 5, 6]], axis=0)
    angle = 0.
    if mode not in ("identity", "stronger", "weaker"):
        x = first[-1] - first[0]
        h = axis(first, "replan_" + ("ring" if mode == "common" else mode))
        if mode != "endpoint" and h.any():
            x = .25*x + .75*np.linalg.norm(x)*h
        err = second[0] - first[-1]
        norm = np.linalg.norm(x)
        if min(norm, np.linalg.norm(err)) > 1.e-6:
            u = x/norm
            y = x + err
            along = u @ y
            w = y - u*along
            w -= u*(u @ w)
            if np.linalg.norm(w) > 1.e-6:
                v = w/np.linalg.norm(w)
                angle = .5*min(1.05, np.arctan2(np.linalg.norm(w), along))
                basis = np.column_stack((u, v))
                c, s = np.cos(angle), np.sin(angle)
                q = np.array([[c, s], [-s, c]])
                d = d + (d @ basis) @ (q - np.eye(2)) @ basis.T
    error = second[1] - second[0] - d.sum(0)
    coeff = np.zeros(5)
    a = d[keep:].T
    energy = (a*a).sum()/a.shape[1]
    if energy > 1.e-12:
        if mode in ("stronger", "weaker"):
            coeff[keep:] = .25 if mode == "stronger" else -.25
        else:
            aug = np.vstack((a, np.eye(a.shape[1])*np.sqrt(.2*energy)))
            if mode == "common":
                aug = aug.sum(axis=1, keepdims=True)
            r = np.r_[error, np.zeros(a.shape[1])]
            beta = np.linalg.lstsq(aug, r, rcond=None)[0]
            coeff[keep:] = np.clip(beta, -.5, .5)
    residual = error - coeff @ d
    return coeff, angle, error@error, residual@residual


def candidates(x: np.ndarray, y: np.ndarray, plan: np.ndarray, stats: np.ndarray) -> dict:
    """Complete all proposals for a batch before accessing any physics or outcomes."""
    commands = inverse_transform(plan, stats).reshape(len(x), 5, 5, 2)
    x_t, y_t, u = map(torch.from_numpy, (x, y, commands))
    out = {}
    for keep in (0, 2):
        for mode in policy.MODES:
            value = policy.revise(x_t, y_t, u, mode, keep=keep)
            data = [value.corrections, value.angle, value.before, value.after]
            verified = list(zip(*(reference(a, b, mode, keep) for a, b in zip(x, y, strict=True))))
            for t, expected in zip(data, verified, strict=True):
                check(np.allclose(t.numpy(), expected, atol=1.e-10, rtol=1.e-9), "Wrong block inversion")
            alpha = value.corrections.numpy()
            expected = (commands * (1.+alpha[:, :, None, None])).astype(np.float32)
            check(np.array_equal(expected, value.commands.numpy()) and np.all(abs(alpha) <= .5)
                  and np.array_equal(commands[:, :keep], expected[:, :keep]), "Different physical correction")
            out[f"k{keep}_{mode}"] = (expected.reshape(len(x), 25, 2), *(v.numpy() for v in data))
    return out


def evaluate(payload: tuple) -> list:
    """Score a completed plan in the unchanged environment. No reward enters the plans."""
    initial, seed, first, nominal, before, duration, variants = payload
    check(simulate(initial, seed, first, nominal) == (bool(before), duration), "Baseline simulation drift")
    result = []
    for command in variants:
        after, stop = simulate(initial, seed, first, command)
        diff = np.flatnonzero((nominal[:min(stop, duration)-25] != command[:min(stop, duration)-25]).any(1))
        check(len(diff) or (bool(before), duration) == (after, stop), "Outcome changed without issued command")
        result.append(dict(success=bool(after), stop=stop, first_change=int(26+diff[0]) if len(diff) else None))
    return result


def counts(rows: list[dict], name: str, gated: bool) -> dict:
    """Count the actual common-prefix changes. Early successes are included unchanged."""
    attempted = [r for r in rows if r["live"] and (r["gate"] or not gated)]
    output = [r["outputs"][name] for r in attempted]
    net = [int(d["success"])-int(r["direct"]) for r, d in zip(attempted, output, strict=True)]
    base = sum(r["direct"] for r in rows)
    improvement = [d["pred_before"] - d["pred_after"] for d in output]
    return dict(n=len(rows), base=base, successes=base+sum(net), rescued=net.count(1), harmed=net.count(-1),
                attempted=len(attempted), changed=sum(d["first_change"] is not None for d in output),
                surrogate_reduced=sum(v > 1.e-10 for v in improvement),
                prediction_proxy_gain=float(sum(improvement)/len(output)) if output else None,
                harmed_despite_proxy_gain=sum(d < 0 and v > 1.e-10 for d, v in zip(net, improvement)),
                net_by_weight={str(w): sum(d for r, d in zip(attempted, net) if r["weight"] == w) for w in TRAIN})


def report(kind: str, workers: int) -> dict:
    folder = measured.WORK / measured.CASES[kind]
    parent = folder / "measured_rescues.json"
    file = folder / "complete_plans.json"
    plans, markers = read(file), read(parent)
    check(plans["parent"] == sha256_file(parent) and plans["kind"] == markers["kind"] == kind
          and markers["scope"] == "posthoc_measured_actions_only", "Wrong completed panel")
    summary = folder/("summary.json" if kind == "selection" else "temporal_summary.json")
    check(markers["parent"] == sha256_file(summary), "Different results")
    origin = read(summary)
    inputs = origin if kind == "selection" else origin["inputs"]
    stats = np.array(plans["stats"])
    rows = markers["records"]
    methods = None
    check(len(rows) == 1800 and len(plans["cells"]) == 18, "Missing development data")
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for key, cell in sorted(plans["cells"].items()):
            files = [folder/f"{key}-{m}.json" for m in ("direct", "identity")]
            check(all(sha256_file(f) == inputs["file_sha256"][f.name] for f in files), "Raw input drift")
            ref, identity = map(read, files)
            check(ref["split"] == "dev" and ref["task"] == "pusht" and ref["actuator"] == "nominal",
                  "Only ordinary PushT development")
            paired(ref, identity)
            trace = identity["trace"]
            slots = trace["solver_calls"][1]["slots"]
            x = unpack(trace["identity_latents"][0], 100)[slots]
            y = unpack(trace["identity_latents"][1], len(slots))
            blocks = np.asarray(cell["plan"], dtype=np.float32)
            nominal = inverse_transform(blocks, stats)
            check(slots == cell["slots"] and digest(stats) == trace["action_statistics_sha256"]
                  and digest(blocks) == trace["solver_calls"][1]["plan_sha256"] == cell["plan_sha256"]
                  and digest(nominal) == cell["commands"], "Reconstructed plan changed")
            choices = candidates(x, y, blocks, stats)
            check(methods is None or methods == list(choices), "Varying arms")
            methods = list(choices)
            initial, sent = initial_states(ref, DEFAULT_HOME), executed(ref)
            batch = [r for r in rows if r["weight"] == ref["train_seed"] and r["draw"] == ref["eval_seed"]]
            check([r["slot"] for r in batch] == list(range(100))
                  and [[r["source"], r["start"]] for r in batch] == ref["starts"]
                  and [r["direct"] for r in batch] == ref["episode_successes"]
                  and [r["slot"] for r in batch if r["live"]] == slots, "Mismatched inputs")
            payloads = []
            for j, i in enumerate(slots):
                duration = trace["live_steps"][i]
                check(np.array_equal(sent[25:duration, i], nominal[j, :duration-25]), "Different baseline")
                payloads.append((initial[i], ref["eval_seed"]+i, sent[:25, i], nominal[j],
                                 batch[i]["direct"], duration, [c[0][j] for c in choices.values()]))
            for j, results in enumerate(pool.map(evaluate, payloads)):
                outputs = {}
                for method, d in zip(methods, results, strict=True):
                    a, alpha, ang, before, after = choices[method]
                    outputs[method] = dict(**d, alpha=alpha[j].tolist(), commands=digest(a[j]),
                                           angle=float(ang[j]), pred_before=float(before[j]),
                                           pred_after=float(after[j]))
                batch[slots[j]]["outputs"] = outputs
            print("Checked", key, len(slots), "full decisions", flush=True)
    sources = [Path(__file__), Path(policy.__file__), ROOT/"mqr/jepa/intact_ring.py",
               *(ROOT/f"analysis/mqr_jepa_intact_{m}.py" for m in ("guarded", "recovery", "replan"))]
    return dict(kind=kind, scope="development_physics_forks_only", parent=sha256_file(file),
                protocol=sha256_file(ROOT/"analysis/mqr_jepa_visual_blocks_protocol.md"),
                sources={p.name: sha256_file(p) for p in sources}, records=rows,
                full={m: counts(rows, m, False) for m in methods},
                progress_gate={m: counts(rows, m, True) for m in methods})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=measured.CASES)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = p.parse_args()
    path = measured.WORK / measured.CASES[args.kind] / "block_revisions.json"
    result = report(args.kind, args.workers)
    if path.exists() or args.verify:
        check(read(path) == result, "Block results changed")
    else:
        write_json(path, result)
    for label in ("full", "progress_gate"):
        for method, row in result[label].items():
            print(label, method, row["successes"], row["rescued"], row["harmed"], row["net_by_weight"])


if __name__ == "__main__":
    main()
