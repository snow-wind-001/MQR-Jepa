"""Audit both goal derivatives and every constrained action on the old E1 starts."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_temporal_reference as ref
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_waypoint as run

prior, clips, sha = run.prior, run.clips, run.sha
METHODS = ("ring", "none", "constant", "instant", "sum", "lag", "swap", "rbf")


def independent(model, z: np.ndarray, u: np.ndarray, goal: np.ndarray, device: str) -> tuple:
    """Rebuild causal windows with one stacked action leaf. Inject both vector cotangents."""
    x = torch.tensor(u, device=device, requires_grad=True)
    y = ref.prior.graph(model, torch.tensor(z[:, 0], device=device), x)
    check(np.array_equal(y.detach().cpu().numpy(), z), "Changed window or start")
    diff = y[:, 1:].detach()-torch.tensor(goal[:, None], device=device)
    losses = .5*diff.square().sum(-1)
    j = losses[:, :4].argmin(1)
    cotangent = torch.zeros_like(diff)
    idx = torch.arange(len(u), device=device)
    cotangent[idx, j] = diff[idx, j]
    early, = torch.autograd.grad(y[:, 1:], x, cotangent, retain_graph=True)
    terminal, = torch.autograd.grad(y[:, -1], x, diff[:, -1])
    return tuple(a.cpu().numpy() for a in (losses, j, terminal, early))


def geometry(z: np.ndarray, u: np.ndarray, name: str) -> np.ndarray:
    if name == "rbf":
        m = u.astype(float).reshape(len(u), 5, 5, -1).mean(2).cumsum(1)
        x = z[:, 1:].astype(float)-z[:, :1]
        q = np.concatenate([x/np.sqrt(2*x.shape[-1]), m/np.sqrt(2*m.shape[-1])], axis=2)
        r = np.square(q).sum(2)[:, :, None]
        k = np.exp(q@q.transpose(0, 2, 1)-.5*(r+r.transpose(0, 2, 1)))
    else:
        h = ref.prefix_features(z, u, name)
        k = h@h.transpose(0, 2, 1)
    return np.eye(5)[None]+k


def resolve(m: np.ndarray, terminal: np.ndarray, early: np.ndarray, loss: np.ndarray) -> dict:
    """Whiten, project onto a Euclidean halfspace, then map the direction back."""
    before, after, rates, coeff, negative = [], [], [], [], []
    for matrix, g, h, value in zip(m, terminal, early, loss, strict=True):
        r = np.linalg.cholesky(matrix)
        y, n = (r.T@v.astype(float).reshape(5, 5, -1).mean(1) for v in (g, h))
        d = r@y
        length = np.linalg.norm(n)
        sign = np.vdot(y, n)
        rate = 0.
        if np.linalg.norm(g.astype(float).reshape(5, 5, -1).mean(1))**2*5 > 1.e-12 and value > 0.:
            rate = min(.2/max(1.e-12, np.linalg.norm(d, axis=1).max()),
                       .5*value/max(1.e-12, 5.*np.vdot(y, y)))
        factor = -min(sign, 0.)/length**2 if length else 0.
        adjusted = r@(y+factor*n)
        limited = min(rate, .2/max(1.e-12, np.linalg.norm(adjusted, axis=1).max()))
        before.append(-rate*d)
        after.append(-limited*adjusted)
        rates.append([rate, limited])
        coeff.append(factor)
        negative.append(sign < 0.)
    return dict(nominal=np.tile(before, (1, 1, 5)), protected=np.tile(after, (1, 1, 5)),
                scale=np.asarray(rates), multiplier=np.asarray(coeff), conflict=np.asarray(negative))


def norm(a: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a.astype(float).reshape(len(a), -1), axis=1)


def peak(a: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a.astype(float).reshape(len(a), 25, -1), axis=2).max(1)


def verify(arrays: dict, z: np.ndarray, u: np.ndarray, other: tuple) -> dict:
    energy, j, g, h = other
    check(np.array_equal(j, arrays["index"]) and np.allclose(energy, arrays["energy"], rtol=1.e-6,
                                                             atol=1.e-7), "Wrong waypoint")
    out = {}
    for key, value in (("terminal", g), ("intermediate", h)):
        error = norm(value-arrays[key])
        check((error <= 1.e-7+1.e-4*norm(value)).all(), "Invalid derivative")
        out[key] = float(error.max())
    check(not np.any(arrays["intermediate"][np.arange(5)[None] > j[:, None]]),
          "Early derivative of a later control")
    change = 0.
    for name in METHODS:
        m = geometry(z, u, name)
        stored = resolve(m, arrays["terminal"], arrays["intermediate"], arrays["energy"][:, 4])
        actual = resolve(m, g, h, energy[:, 4])
        for key, target in stored.items():
            val = arrays[name+"_"+key]
            check(val.shape == target.shape and np.isfinite(val).all() and np.allclose(
                val, target, rtol=2.e-7, atol=1.e-9), "Wrong projection "+name+" "+key)
            if key not in ("nominal", "protected"):
                continue
            diff = norm(val-actual[key])
            change = max(change, float(diff.max()))
            check((diff <= 1.e-7+1.e-4*norm(val)).all() and peak(val).max() <= .2+1.e-7,
                  "Independent gradient or trust radius mismatch")
            for gradient in ([arrays["terminal"], arrays["intermediate"]] if key == "protected"
                             else [arrays["terminal"]]):
                slope = (gradient.astype(float)*val).sum((1, 2))
                check((slope <= 1.e-7*(1.+norm(gradient)*norm(val))).all(), "Not a descent step")
    out["update"] = change
    return out


def report(arrays: dict) -> dict:
    """Pre-action diagnostics only. No real transitions or task successes are read."""
    agg = dict(n=len(arrays["index"]), nearest=np.bincount(arrays["index"], minlength=4).tolist(),
               metrics={})
    guarded = arrays["ring_protected"]
    for name in METHODS:
        raw, fixed = (arrays[name+"_"+k] for k in ("nominal", "protected"))
        new = peak(fixed-raw)
        other = peak(guarded-fixed)
        cos = (fixed.astype(float)*guarded).sum((1, 2))/np.maximum(norm(fixed)*norm(guarded), 1.e-30)
        entry = dict(conflicts=int(arrays[name+"_conflict"].sum()), substantial=int((new > .01).sum()),
                     peak=float(new.max()), mean=float(new.mean()), ring_difference=int((other > .01).sum()),
                     vs_ring=float(other.mean()), cosine=float(cos.mean()))
        for span in ("terminal", "intermediate"):
            for code, delta in (("raw", raw), ("safe", fixed)):
                gain = -(arrays[span].astype(float)*delta).sum((1, 2))
                entry[span+"_"+code] = float(gain.mean())
        agg["metrics"][name] = entry
    return agg


def audit(args) -> None:
    gpu = prior.e1.bind_gpu()
    import eval as evaluator
    from sdpa_policy import sdpa_kernel_context

    folder, cache = run.paths(args.pilot)
    file = folder / "submitted.json"
    commit = read(file)
    plan = run.design(gpu, args.pilot)
    check(plan == read(folder / "design.json") and commit["design"] == sha(folder / "design.json")
          and list(METHODS) == plan["methods"], "Wrong experiment")
    if not args.pilot:
        check(read(file.with_suffix(".verified.json")) == {"record":sha(file)}, "Missing second submission")
    errors, groups = {}, {}
    with sdpa_kernel_context("math"):
        for task, w in run.grid(args.pilot):
            origin, _, seen, u = prior.starts(task, w)
            key = prior.kernel.name(task, w, origin["eval_seed"])
            z = np.delete(seen, 1, axis=1)
            archived, source = run.inputs(task)
            earlier = read(archived / "submitted.json")["batches"][key]
            data = {k:clips.load(cache / key / (k+".npy"), val) for k, val in commit["cells"][key].items()}
            for name in METHODS:
                if name != "rbf":
                    for label, k in (("gradient", "terminal"), ("step", name+"_nominal")):
                        old = clips.load(source / key / name / (label+".npy"), earlier[name][label])
                        check(np.array_equal(old, data[k]) if label == "gradient" else
                              np.allclose(old, data[k], atol=1.e-9, rtol=1.e-7), "Prior solve drift")
            with prior.kernel.load_model(evaluator, task, w) as model:
                other = independent(model, z, u, seen[:, 1], "cuda")
            del model
            torch.cuda.empty_cache()
            errors[key] = verify(data, z, u, other)
            if not args.pilot:
                groups[key] = report(data)
            print("Rebuilt waypoint", key, flush=True)
    check(errors.keys() == commit["cells"].keys() and commit == read(file)
          and plan == run.design(gpu, args.pilot), "Missing or changed cells")
    if not args.pilot:
        run.save(folder / "checks.json", dict(submitted=sha(file), errors=errors, groups=groups), args.verify)
    print("Verified waypoint checks", len(errors), flush=True)


if __name__ == "__main__":
    audit(run.options())
