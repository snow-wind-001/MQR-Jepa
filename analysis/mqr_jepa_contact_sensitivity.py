"""Post hoc Jacobian decomposition on pre-existing, fully audited contact-factor records."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_contact_factors as run

TOLERANCES = (1.e-4, 1.e-6, 1.e-8)


def split(value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project the last dimension of [...,8] onto early contrasts and last-block contrast.

    After removing the constant component, the first subspace changes blocks 1–3 with
    zero sum and fixes block 4. The second has the same change in blocks 1–3.
    """
    if value.ndim < 2 or value.shape[-1] != 8 or not np.isfinite(value).all():
        raise ValueError("Expected finite coefficients on four two-axis commands")
    x = value.astype(np.float64).reshape(*value.shape[:-1], 4, 2)
    early = np.zeros_like(x)
    early[..., :3, :] = x[..., :3, :] - x[..., :3, :].mean(-2, keepdims=True)
    late = x - x.mean(-2, keepdims=True) - early
    return early.reshape(value.shape), late.reshape(value.shape)


def fraction(x: np.ndarray) -> np.ndarray:
    """Fraction of per-row squared Frobenius norm in the early contrast subspace."""
    a, b = split(x)
    a, b = [v.reshape(len(v), -1) for v in (a, b)]
    energy = (x.reshape(len(x), -1)**2).sum(1)
    check(np.allclose((a*a + b*b).sum(1), energy, atol=1.e-20, rtol=1.e-10),
          "Unexpected component changing the endpoint")
    return np.divide((a*a).sum(1), energy, out=np.zeros_like(energy), where=energy > 0.)


def diagnostics(jac: np.ndarray, command: np.ndarray, valid: np.ndarray) -> dict:
    """Measure derivatives on usable rows and report zero command counts separately."""
    n = len(jac)
    if (jac.shape != (n, 4, 8) or command.shape != (n, 25, 2) or valid.shape != (n,)
            or valid.dtype != np.bool_ or not valid.any() or not np.isfinite(command).all()):
        raise ValueError("Incomplete contact proposal")
    shifts = command[:, :20].reshape(n, 4, 5, 2)
    check(np.all(shifts == shifts[:, :, :1]) and not np.any(command[:, 20:])
          and not np.any(jac[~valid]) and not np.any(command[~valid]), "Damaged zero-sum commands")
    active = np.any(shifts != 0., axis=(1, 2, 3))
    j = jac[valid]
    s = np.linalg.svd(j, compute_uv=False)
    a = fraction(j)
    u = shifts[active, :, 0, :].reshape(active.sum(), 8)
    b = fraction(u) if len(u) else None
    ranks = {str(t): np.bincount(np.sum(s > s[:, :1] * t, axis=1), minlength=5).tolist()
             for t in TOLERANCES}
    weight = s**2
    power = np.divide(weight, weight.sum(1, keepdims=True), out=np.zeros_like(weight),
                      where=weight.sum(1, keepdims=True) > 0.)
    # Participation ratio, with 0 assigned to a zero derivative.
    concentration = (power**2).sum(1)
    effective = np.divide(1., concentration, out=np.zeros_like(concentration), where=concentration > 0.)

    def quant(v):
        return np.quantile(v, [0., .25, .5, .75, 1.], axis=0).tolist()

    return dict(n=n, valid=int(valid.sum()), changed_before_rounding=int(active.sum()), ranks=ranks,
                singular=quant(s), participation=quant(effective), frobenius=quant(np.linalg.norm(s, axis=1)),
                early_energy=quant(a), early_shift_energy=quant(b) if b is not None else None,
                shift_norm=quant(np.linalg.norm(u, axis=1)) if b is not None else None)


def aggregate() -> dict:
    """Rejoin the archived derivatives to individual physical outcomes using all three IDs."""
    index, outcome = [run.OUT / k for k in ("receipts.json", "outcomes.json")]
    book, data = read(index), read(outcome)
    check(len(book["cells"]) == 36 and data["receipts"] == run.sha(index)
          and book["design"] == run.sha(run.OUT / "design.json"), "Changed or missing trials")
    rows = {(r["weight"], r["source"], r["start"]): (p, r)
            for p, entries in data["records"].items() for r in entries}
    check(len(rows) == 3600 and set(data["checks"]) == set(book["cells"]), "Incomplete prior audit")
    grouped = defaultdict(list)
    for key, signature in book["cells"].items():
        weight = int(key.split("-s")[1].split("-")[0])
        path = run.OUT / "cells" / (key + ".json")
        check(run.sha(path) == signature and weight in TRAIN, "Receipt mismatch")
        cell = read(path)
        group = [rows.pop((weight, e, t)) for e, t in cell["origins"]]
        check(len(group) == 100 and all(p == group[0][0] for p, _ in group), "Invalid cell")
        panel = group[0][0]
        for name in run.SPECS:
            v = run.fit.retrieve(run.CACHE / key / ("proposal_" + name + ".npz"), cell["proposals"][name])
            outcome_rows = np.asarray([[r["arms"][name]["first"]["late"],
                                        r["arms"][name]["success"] - r["arms"]["late"]["success"]]
                                       for _, r in group], dtype=int)
            grouped[panel, name].append((v["derivative"], v["command"], v["valid"], outcome_rows))
    check(not rows, "Unmatched outcomes")
    summary = {}
    for (panel, name), parts in grouped.items():
        jac, shift, valid, pairs = [np.concatenate(v) for v in zip(*parts, strict=True)]
        stats = diagnostics(jac, shift, valid)
        saved, lost = [int(np.count_nonzero(pairs[:, 1] == j)) for j in (1, -1)]
        changed = int(np.count_nonzero(pairs[:, 0]))
        prior = data["summary"][panel]["comparisons"]
        net, condition = name.rsplit("_", 1)
        ref = prior[net]["late"][condition]
        check(stats["n"] == 1800 and [saved, lost, changed] == [ref[f] for f in ("saved", "lost", "changed")]
              and np.all((pairs[:, 1] == 0) | (pairs[:, 0] > 0)), "Unmatched control effects")
        if net in ("ring", "gru") and condition in ("R", "X"):
            check(stats["early_energy"][-1] < 1.e-20 and sum(stats["ranks"]["1e-08"][3:]) == 0,
                  "Boundary-only hypothesis failed")
        summary.setdefault(panel, {})[name] = dict(**stats, changes=changed, saved=saved, lost=lost)
    return dict(source=run.sha(outcome), implementation=run.sha(Path(__file__)),
                quantiles=[0., .25, .5, .75, 1.], summary=summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    run.clips.save(run.OUT / "sensitivity.json", aggregate(), args.verify)
    print("Checked the first-stage derivatives in 36 paired batches")
