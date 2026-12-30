"""Numerically recover the raw-anchored residual fits and compare with hard anchoring."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_growth_stream as old
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_growth_anchor as run

OUTPUT = run.frames.OUT/"growth_anchor.json"
COMMON = ("frozen", "signed", "predicted")
diagnostics = {}
numpy_decode = old.decode


def maximum(key: str, values: np.ndarray, bound: float) -> None:
    """Bounds on individual stages before a near-dependent column is normalized."""
    error = float(np.abs(values).max())
    check(error < bound, f"{key} exceeds {bound}: {error:g}")
    diagnostics[key] = max(error, diagnostics.get(key, 0.))


def checked_decode(pairs: list) -> np.ndarray:
    """First check the unscaled CPU solve, then preserve the original order of roundoff."""
    reference = numpy_decode(pairs)
    gram = rhs = None
    for x, y in pairs:
        if not len(x):
            continue
        u, v = [torch.as_tensor(t, dtype=torch.float64, device="cuda:0") for t in (x, y)]
        g, h = u.T@u, u.T@v
        gram = g if gram is None else gram+g
        rhs = h if rhs is None else rhs+h
    inv = gram.diag().sqrt().reciprocal()
    lhs = gram*inv[:, None]*inv[None, :]+.01*torch.eye(len(gram), device=inv.device, dtype=inv.dtype)
    result = (inv[:, None]*torch.linalg.solve(lhs, rhs*inv[:, None])).cpu().numpy()
    maximum("independent_inverse", reference-result, 1.e-9)
    return result


def raw_frame(start: np.ndarray, path: np.ndarray, commands: np.ndarray, w: np.ndarray,
              scale: float, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Verify every unnormalized residual, then use its checked direction in the next projection.

    An end-to-end trigonometric recomputation loses accuracy near rank loss.
    Preserve GPU rounding within each column, independently certify its defining
    equations in the augmented space and check the normalized frame as a whole.
    """
    x = np.diff(np.concatenate((start[:, None], path), 1), axis=1)
    u = commands.reshape(len(start), 5, 5, 2).sum(2)
    z = path[:, -1]
    original = old.directions(x, u, mode, scale)
    device = "cuda:0"
    dx, du, dw, dz = [torch.as_tensor(a, device=device) for a in (x, u, w, z-start)]
    actual = {"fixed": "ring", "complete": "fifo"}.get(mode, mode)
    columns = run.growth.ring_vectors(dx, du, scale, actual, len(original))
    maximum("raw_rotation", np.stack(original, 1)-torch.stack(columns, 1).cpu().numpy(), 1.e-12)
    raw = np.stack([z-start, x[:, -1], *original], 1)
    full = old.augmented(raw, w, scale)

    def inner(a, b):
        return (a*b).mean(1) + ((a@dw)*(b@dw)).mean(1)/(5.*scale)**2

    rows, remainders = [], []
    for column in [dz, dx[:, -1], *columns]:
        v = column
        for _ in range(2):
            for before in rows:
                v = v-inner(v, before)[:, None]*before
        size = inner(v, v).sqrt()
        on = size > 1.e-9*inner(column, column).sqrt().clamp_min(1.)
        rows.append(torch.where(on[:, None], v/size[:, None].clamp_min(1.e-24), 0.))
        remainders.append(v)
    q = torch.stack(rows, 1).cpu().numpy()
    vectors = old.augmented(q, w, scale)
    residuals = old.augmented(torch.stack(remainders, 1).cpu().numpy(), w, scale)
    # In exact arithmetic the residual is (I-QQ') applied to the input.
    # Compute all projections simultaneously using the trigonometric reference.
    cross = np.tril(full@vectors.transpose(0, 2, 1), -1)
    desired = full-cross@vectors
    maximum("pre_normalization", desired-residuals, 1.e-12)
    threshold = np.maximum(1., np.linalg.norm(full, axis=2))*1.e-9
    sizes = np.linalg.norm(desired, axis=2)
    valid = sizes > threshold
    check(np.array_equal(valid, np.any(q != 0., axis=2)), "Inconsistent effective rank")
    maximum("orientation", desired*valid[:, :, None]-sizes[:, :, None]*vectors, 1.e-12)
    diag = np.eye(q.shape[1])[None]*valid[:, :, None]
    maximum("joint_gram", vectors@vectors.transpose(0, 2, 1)-diag, 1.e-12)
    if mode in ("ring", "swap", "sum"):
        norms = sizes[:, -1]
        entry = diagnostics.setdefault(mode, dict(rows=0, smaller_than_1e_7=0, inactive=0, smallest=1.))
        entry["rows"] += len(norms)
        entry["smaller_than_1e_7"] += int((norms < 1.e-7).sum())
        entry["inactive"] += int((~valid[:, -1]).sum())
        entry["smallest"] = min(entry["smallest"], float(norms.min()))
    if mode == "complete":
        check(not np.any(q[:, -1]), "Expected a redundant last direction")
    return z, q


class RawReference(old.Reference):
    def predictions(self, inputs: tuple, weights: np.ndarray, sigma: float) -> dict:
        predictions = super().predictions(inputs, weights, sigma)
        z, path, commands = inputs
        gap = commands.sum(1)-(path[:, -1]-z)@weights
        predictions["signed"] = path[:, -1]+np.linalg.lstsq(weights.T, gap.T, rcond=None)[0].T
        return predictions


def shared_controls() -> None:
    """No change to either W or to any common predicted endpoint and command."""
    earlier, later = read(run.old.OUTPUT), read(run.OUTPUT)
    check(earlier["code"] == run.old_versions() and later["code"] == run.versions(), "Unverified inputs")
    for key, row in later["panels"].items():
        prev = earlier["panels"][key]
        a = run.old.load(key, prev["arrays"])
        b = run.load(key, row["arrays"])
        check(all(np.array_equal(a[t], b[t]) for t in ("w", "first_w", "slots")), "Shared W differs")
        for name in COMMON:
            for field in ("first", "second", "physical", "request"):
                i = run.ARMS.index(name)
                check(np.array_equal(a[field][i], b[field][i]), "Control drift "+field+" "+name)


def paired(rows: list, earlier: list) -> dict:
    key = lambda r: (r["panel"], r["weight"], r["draw"], r["slot"])
    previous = {key(r): r for r in earlier}
    check(len(previous) == len(rows) == len({key(r) for r in rows}) == 3600, "Missing control")
    combined = []
    for r in rows:
        old_row = previous[key(r)]
        check({k: v for k, v in old_row.items() if k != "results"} ==
              {k: v for k, v in r.items() if k != "results"}, "Changed initial state or stop")
        if r["steps"] <= 25:
            combined.append(r)
        else:
            check(all(old_row["results"][m] == r["results"][m] for m in COMMON), "Different fixed controls")
            combined.append(dict(r, results={"hard": old_row["results"]["dynamic"], **r["results"]}))
    out = {}
    for label in ("validation", "replication"):
        sample = [r for r in combined if r["panel"] == label]
        report = old.late.physical.compare(sample, ("hard", *run.ARMS), "hard")
        report["changed"] = sum(r["steps"] > 25 and
                                r["results"]["dynamic"]["executed"] != r["results"]["hard"]["executed"]
                                for r in sample)
        out[label] = report
    return out


def evaluate(workers: int, verify: bool) -> None:
    diagnostics.clear()
    check(run.e1.bind_gpu() == read(run.OUTPUT)["gpu"], "Wrong GPU")
    earlier = read(old.OUTPUT)
    check(earlier["code"] == run.e1.sha256_file(Path(old.__file__)), "Wrong hard-anchor audit")
    shared_controls()
    with patch.object(old, "run", run), patch.object(old, "Reference", RawReference), \
            patch.object(old, "frame", raw_frame), patch.object(old, "decode", checked_decode):
        checked = old.check_all()
    print("Checked numeric decisions", len(checked), flush=True)
    earliest = {m: 51 if m == "frozen" else 36 for m in run.ARMS}
    results = old.late.replay(run, earliest, ("frozen", "masked", "basic", "signed", "two", "three", "complete"), workers)
    results.update(checks=checked, effects=old.effects(results, checked), code=run.e1.sha256_file(Path(__file__)),
                   parent=run.e1.sha256_file(run.OUTPUT), previous=run.e1.sha256_file(old.OUTPUT),
                   paired=paired(results["rows"], earlier["rows"]), numeric=diagnostics)
    run.frames.save(OUTPUT, results, verify)
    print("Verified raw anchors", len(results["rows"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    evaluate(args.workers, args.verify)
