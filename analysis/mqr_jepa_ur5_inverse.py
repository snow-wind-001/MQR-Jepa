"""Rebuild inverse feedback with full-prefix solves, analytical tangent maps and an explicit predictor."""
from __future__ import annotations

import gc
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve, solve_triangular
from scipy.spatial.distance import cdist
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_compact_recording as compact
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_ur5_inverse as run

legacy, prior, old, fit = compact.legacy, run.prior, run.old, run.fit
KINDS = ("ring", "none", "sum", "ema", "fifo", "no_error", "no_jepa", "plane", "flat")
RECIPES = (*KINDS, "swap", "reset", "fixed")
ORDER = (*RECIPES, "uncalibrated", "predictor_only", "commands_only")


def maxerr(x: np.ndarray, y: np.ndarray) -> float:
    check(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), "Invalid array")
    return float(np.abs(x-y).max(initial=0.))


def tangent(raw: np.ndarray, samples: np.ndarray, cotangent: np.ndarray) -> np.ndarray:
    """Backpropagate through the row norm cap and the frozen support scale."""
    mu = samples.mean(0)
    scale = max(1.e-10, np.linalg.norm(samples-mu)/np.sqrt(len(samples)))
    x = raw-mu
    r = np.linalg.norm(x, axis=1, keepdims=True)
    correction = x*(cotangent*x).sum(1, keepdims=True) / np.maximum(1.e-30, r*r)
    return (cotangent-np.where(r > 3*scale, correction, 0.))/np.maximum(scale, r/3.)


def response(x: np.ndarray, atoms: np.ndarray, weights: np.ndarray, skip: np.ndarray,
             goal: np.ndarray) -> tuple:
    """Derivative of the exact dot plus Gaussian kernel, with the regression map held fixed."""
    exponent = np.exp(-.5*cdist(x, atoms, "sqeuclidean"))
    forecast = skip+.5*(x@atoms.T+exponent)@weights
    dual = (forecast-goal)@weights.T
    return forecast, .5*((dual+dual*exponent)@atoms-(dual*exponent).sum(1, keepdims=True)*x)


class Geometry:
    """Full independent CPU mapping and refit, with no access to inverse-control features."""

    def __init__(self, data: dict, size: int, kind: str, task: str):
        self.kind = kind
        self.n = size
        self.task = task
        self.now = data["z"][:, 5]
        self.raw = [data["context"][:, -1]-self.now, data["raw"][:, 25:].sum(1),
                    data["raw"][:, 25:].reshape(len(self.now), -1)]
        terms, truth, self.cap = legacy.task_features(data, task, size)
        targets = truth-self.now if task == "f25" else truth
        self.center = targets[:size].mean(0)
        self.target = targets-self.center
        lookup, _ = compact.features(legacy.events(data, size), terms, kind, size)
        self.inputs = lookup
        self.factor = (1. if kind == "none" else np.sqrt(.85)) / np.sqrt(3 if kind == "no_jepa" else 4)
        anchors = np.random.default_rng(49031).permutation(size)[:256]
        self.atoms = lookup["online"][anchors]
        self.lower = np.linalg.cholesky(legacy.covariance(self.atoms, self.atoms)+1.e-6*np.eye(len(anchors)))
        self.design = solve_triangular(self.lower, legacy.covariance(self.atoms, lookup["online"]), lower=True).T

    def refit(self, stop: int) -> np.ndarray:
        x = self.design[:stop]
        w = solve(x.T@x+.05*np.eye(x.shape[1]), x.T@self.target[:stop], assume_a="pos")
        return solve_triangular(self.lower.T, w, lower=False)

    def plan(self, sl: slice) -> np.ndarray:
        return legacy.covariance(self.inputs["online"][sl], self.atoms)@self.refit(sl.start)+self.center

    def correct(self, sl: slice, proposal: np.ndarray, predicted: np.ndarray, goal: np.ndarray,
                variant: str) -> tuple:
        """Replace only imagined motion and proposed commands in the feature map."""
        key = variant if variant in ("swap", "reset") else "online"
        features = self.inputs[key][sl].copy()
        widths = self.now.shape[1]
        vectors = (predicted-self.now[sl], proposal.sum(1), proposal.reshape(len(proposal), -1))
        fields, begin = {}, widths
        for j, val in enumerate(vectors):
            if not j and self.kind == "no_jepa":
                continue
            fields[j] = slice(begin, begin+val.shape[1])
            features[:, fields[j]] = self.factor * legacy.scale(val, self.raw[j][:self.n])
            begin += val.shape[1]
        w = self.refit(self.n if variant == "fixed" else sl.start)
        result, grad = response(features, self.atoms, w, self.center+self.now[sl], goal)
        parts = {j:tangent(vectors[j], self.raw[j][:self.n], grad[:, span]*self.factor)
                 for j, span in fields.items()}
        return result, parts[2].reshape(proposal.shape)+parts[1][:, None], parts.get(0)


def imagine(model, z: np.ndarray, previous: np.ndarray, plan: np.ndarray, units: np.ndarray) -> tuple:
    """Explicit three-state sliding windows. Only the current proposed actions receive gradients."""
    device = next(model.parameters()).device
    normalized = torch.tensor(((plan-units[0])/units[1]).reshape(-1, 5, 10), dtype=torch.float32,
                              device=device, requires_grad=True)
    past = torch.tensor(((previous[:, -10:]-units[0])/units[1]).reshape(-1, 2, 10),
                        dtype=torch.float32, device=device)
    initial = torch.tensor(z[:, -3:], device=device, dtype=torch.float32)
    states = list(initial.unbind(1))
    all_commands = torch.cat((past, normalized), 1)
    for j in range(5):
        tokens = model.action_encoder(all_commands[:, j:j+3])
        context = torch.stack(states[-3:], 1)
        hidden = model.predictor(context, tokens)
        projected = model.pred_proj(hidden.flatten(0, 1)).reshape_as(context)
        states.append(projected[:, -1])

    def backward(weight):
        if weight is None:
            return np.zeros_like(plan)
        vector = torch.as_tensor(weight, device=device, dtype=torch.float32)
        u, = torch.autograd.grad(states[-1], normalized, vector, retain_graph=True)
        return u.cpu().numpy().astype(float).reshape(plan.shape)/units[1]

    return states[-1].detach().cpu().numpy().astype(float), backward


def projected(gradient: np.ndarray, radius: float) -> np.ndarray:
    averaged = np.stack([a.sum(axis=1)/5 for a in np.split(gradient, 5, axis=1)], axis=1)
    norm = np.linalg.norm(averaged, axis=-1).max(axis=1)
    bounded = -radius*averaged/np.maximum(1.e-12, norm[:, None, None])
    return np.repeat(bounded, 5, axis=1)


def check_cell(model, raw: dict, units: np.ndarray, record: dict, stored: dict, pilot: bool) -> dict:
    data = {k:v.astype(float) for k,v in raw.items()}
    ids = data["starts"][:, 0].astype(int)
    start = 72 if pilot else 80
    n = int((ids < start).sum())
    k = Geometry(data, n, "none", "policy")
    maps = {name:Geometry(data, n, name, "f25") for name in KINDS}
    radius = float(np.median(np.linalg.norm(data["raw"][:n, 25:], axis=2)))
    actions = (k.target+k.center).reshape(len(ids), 25, 2)
    groups = [slice(int(np.searchsorted(ids, i)), int(np.searchsorted(ids, i+4))) for i in range(
              start, int(ids[-1])+1, 4)]
    check(record["n"] == n and len(groups) == len(record["logs"]) == record["clock"] and
          record["stats"] == units.tolist() and abs(radius-record["radius"]) < 1.e-12 and
          abs(k.cap-record["cap"]) < 1.e-12, "Changed UR5 timing or action units")
    check(record["anchors"] == np.random.default_rng(49031).permutation(n)[:256].tolist(), "Changed anchors")
    check(np.array_equal(stored["grad_ring"],
                         stored["grad_predictor_only"]+stored["grad_commands_only"]),
          "The two stored derivative channels do not reconstruct the full gradient")
    totals = dict(base=0., target=0., gradient=0., scale=0., command=0., actual=0.)
    seen, directions = set(), {name: [] for name in ORDER}
    for step, (sl, info) in enumerate(zip(groups, record["logs"], strict=True)):
        ix = slice(sl.start-n, sl.stop-n)
        check(info["before"] == sl.start and info["batch"] == step and info["n"] == sl.stop-sl.start,
              "Stale forecast")
        z, goal = data["z"][sl, :6], data["z"][sl, 10]
        u = stored["u_base"][ix]
        seen.add("u_base")
        totals["base"] = max(totals["base"], maxerr(k.plan(sl).reshape(u.shape), u))
        predicted, backward = imagine(model, z, data["raw"][sl, :25], u, units)
        grad = {}
        for name in (*RECIPES, "uncalibrated"):
            if name == "uncalibrated":
                result = predicted
                direct, response_vector = np.zeros_like(u), predicted-goal
            else:
                head = maps[name] if name in maps else maps["ring"]
                result, direct, response_vector = head.correct(sl, u, predicted, goal, name)
            indirect = backward(response_vector)
            grad[name] = direct+indirect
            if name == "ring":
                grad["commands_only"], grad["predictor_only"] = direct, indirect
            totals["target"] = max(totals["target"], maxerr(result, stored["target_"+name][ix]))
            seen.add("target_"+name)
        del backward
        computed = {}
        for name in ORDER:
            grad_record = stored["grad_"+name][ix]
            seen.add("grad_"+name)
            totals["gradient"] = max(totals["gradient"],
                                     maxerr(grad_record, grad[name])/max(1., np.abs(grad_record).max()))
            computed[name] = projected(grad[name], radius)
        alpha = []
        for name in ORDER:
            if not step:
                alpha.append(0.)
            else:
                d = np.concatenate(directions[name])
                residual = actions[n:sl.start]-stored["u_base"][:sl.start-n]
                estimate = np.vdot(d, residual)/(25*radius**2+np.vdot(d, d))
                alpha.append(float(np.clip(estimate, 0., .5)))
            directions[name].append(computed[name])
        totals["scale"] = max(totals["scale"], maxerr(np.array(alpha), np.array(info["alpha"])))
        compare = {"reversed":u-alpha[0]*computed["ring"]}
        for j, key in enumerate(ORDER):
            compare[key] = u+alpha[j]*computed[key]
            compare["quarter_"+key] = u+.25*computed[key]
            compare["same_"+key] = u+alpha[0]*computed[key]
        for key, v in compare.items():
            seen.add("u_"+key)
            totals["command"] = max(totals["command"], maxerr(v, stored["u_"+key][ix]))
        for name, h in maps.items():
            actual = h.plan(sl)+h.now[sl]
            seen.add("observed_"+name)
            totals["actual"] = max(totals["actual"], maxerr(actual, stored["observed_"+name][ix]))
    check(set(stored) == seen and all(len(v) == len(ids)-n for v in stored.values()), "Unexpected array")
    check(max(totals["base"], totals["actual"]) < 1.e-10 and totals["target"] < 1.e-6
          and totals["gradient"] < 1.e-4 and totals["scale"] < 1.e-5 and totals["command"] < 1.e-6,
          f"Failed UR5 inverse recomputation {totals}")
    return totals


def rows(data: dict, output: dict) -> dict:
    keep = data["starts"][:, 0] >= 80
    ids = data["starts"][keep, 0].astype(int)
    truth = data["raw"][keep, 25:].astype(float)
    check(np.array_equal(np.unique(ids), np.arange(80, 136)), "Incomplete recording")
    fields = {k[2:]:v for k,v in output.items() if k.startswith("u_")}
    fields["zero"] = np.zeros_like(truth)
    result = {}
    for name, command in fields.items():
        e = command-truth
        values = dict(mse=np.square(e).mean((1, 2)), first=np.square(e[:, 0]).mean(1),
                      first5=np.square(e[:, :5]).mean((1, 2)), total=np.square(e.sum(1)).mean(1),
                      last5=np.square(e[:, -5:]).mean((1, 2)))
        if name in ORDER:
            d = (fields["quarter_"+name]-fields["base"])*4.
            values["alignment"] = ((truth-fields["base"])*d).mean((1, 2))
            values["power"] = np.square(d).mean((1, 2))
        result[name] = {key:[float(v[ids == i].mean()) for i in range(80, 136)] for key,v in values.items()}
    return dict(episodes=result, changes={k:int((v != fields["base"]).any((1, 2)).sum())
                                         for k,v in fields.items() if k != "zero"})


def summarize(panels: list[dict]) -> dict:
    sample = panels[0]["episodes"]
    columns = {k:{j:np.mean([panel["episodes"][k][j] for panel in panels], axis=0)
               for j in sample[k]} for k in sample}
    groups = {}
    for key, (lo, hi) in legacy.GROUPS.items():
        sl = slice(lo-80, hi-80)
        means = {k:{j:float(v[sl].mean()) for j,v in fields.items()} for k, fields in columns.items()}
        for values in means.values():
            for name in ("mse", "first", "first5", "total", "last5"):
                values["relative_"+name] = values[name]/means["zero"][name]
        groups[key] = means
    draws = np.random.default_rng(73513).integers(14, size=(10000, 14))
    diff = {}
    base = columns["ring"]["mse"]
    denominator = columns["zero"]["mse"].reshape(14, 4).mean(1)[draws].mean(1)
    for name, model in columns.items():
        err = model["mse"]-base
        replicates = err.reshape(14, 4).mean(1)[draws].mean(1)/denominator
        diff[name] = dict(other_minus_ring=float(err.mean()/columns["zero"]["mse"].mean()),
                          ci=np.quantile(replicates, [.025, .975]).tolist(), wins=int((err > 0).sum()),
                          losses=int((err < 0).sum()))
    return dict(groups=groups, comparison=diff)


def audit(args) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    root, cache = run.folders(args.pilot)
    boot = root / "submitted.json"
    record = read(boot)
    spec = run.design(gpu)
    check(spec == read(root / "design.json") and record["design"] == run.sha(root / "design.json")
          and record["pilot"] == args.pilot and spec["directions"] == list(ORDER), "Different test")
    if not args.pilot:
        check(read(boot.with_suffix(".verified.json")) == {"record":run.sha(boot)}, "Missing second run")
    archive, _ = prior.inventory(args.pilot)
    _, _, seeds, cameras = run.paths(args.pilot)
    weights = read(fit.tokens.OUT)["weights"]
    panels, errors = {}, {}
    with sdpa_kernel_context("math"):
        for w in seeds:
            model = fit.checkpoint(w, weights[str(w)])
            for view in cameras:
                label = f"{view}-s{w}"
                entry = record["cells"][label]
                raw, units = run.load(gpu, archive, w, view)
                stored = fit.retrieve(cache / (label+".npz"), entry["arrays"])
                errors[label] = check_cell(model, raw, units, entry, stored, args.pilot)
                if not args.pilot:
                    check(entry["gaps"] == run.validate_old(label, stored), "Different historical calibration")
                    panels[label] = rows(raw, stored)
                print("Rebuilt UR5 inverse", label, errors[label], flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(errors.keys() == record["cells"].keys() and read(boot) == record and run.design(gpu) == spec,
          "Missing or altered recording")
    if not args.pilot:
        previous = read(prior.OUT / "scores.json")
        summaries = {}
        for label in ("both", *cameras, *map(str, seeds)):
            keys = [k for k in panels if label == "both" or k.startswith(label+"-") or k.endswith("-s"+label)]
            summaries[label] = summarize([panels[k] for k in keys])
            if label in ("both", *cameras):
                for group, names in summaries[label]["groups"].items():
                    expected = previous["summary"][label]["policy"]["groups"][group]["none"]
                    check(abs(names["base"]["relative_mse"]-expected["relative_mse"]) < 1.e-10,
                          "Changed common UR5 policy score")
        run.signed(root / "scores.json", dict(submitted=run.sha(boot), panels=panels, errors=errors,
                   summaries=summaries), args.verify)
    print("Verified UR5 inverse reconstruction", len(errors), flush=True)


if __name__ == "__main__":
    audit(prior.options())
