"""Measure pre-update and frozen PushT forecasts against actually reached images.

Only the source split updates the regressions. The scoring loop obtains the
measurements, goals and stop masks after all forecasts for a batch are fixed.
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_features import spectrum
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc
from mqr.jepa import arrival_memory as memory

METHODS = (*memory.MODES, "command")
LEARN = tuple(m for m in METHODS if m not in ("frozen", "hold"))
PROTOCOL = ROOT/"analysis/mqr_jepa_arrival_memory_protocol.md"
CACHE = enc.HOME/"cache/pusht-arrival-memory"
OUTPUT = frames.OUT/"memory.json"
REPORT = frames.OUT/"forecast.json"


def masks(steps: np.ndarray, plan: np.ndarray, slots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return reached and still-live [N,5] masks at actual times 5,10,...,50."""
    check(steps.ndim == 1 and len(steps) and np.all((steps >= 1) & (steps <= 50)),
          "Expected one stop in [1,50] per start")
    live = np.flatnonzero(steps > 25)
    check(np.array_equal(slots, np.r_[np.arange(len(steps)), live]) and
          np.array_equal(plan, np.r_[np.zeros(len(steps)), np.ones(len(live))]), "Reassigned live slot")
    times = plan[:, None]*25 + np.arange(5, 26, 5)
    return times <= steps[slots, None], times < steps[slots, None]


def splits(panels: dict) -> dict:
    """Compute normalization coverage, separately from physical source overlap."""
    pools, tests = {}, {}
    for label, (_, _, prefix) in frames.PANELS.items():
        draws = sorted({r["draw"] for r in panels.values() if r["panel"] == label})
        rows = [read(enc.HOME/"cache"/f"{prefix}-pusht-{d}.json")["splits"] for d in draws]
        pools[label] = set(rows[0]["train"])
        tests[label] = set().union(*(row["test"] for row in rows))
        check(len(rows) == 6 and len(tests[label]) == 600 and
              all(pools[label] == set(r["train"]) for r in rows) and pools[label].isdisjoint(tests[label]),
              "Changed action scaling pool")
    check(len(set().union(*tests.values())) == 1800, "Origin leakage")
    return {k: dict(pool=len(pool), intersections={t: len(pool & a) for t, a in tests.items()})
            for k, pool in pools.items()}


def inputs() -> tuple[dict, dict]:
    encoded, parent = read(enc.OUTPUT), read(enc.FRAMES)
    check(encoded["code"] == enc.code() and encoded["frames_sha256"] == e1.sha256_file(enc.FRAMES)
          and parent["inputs"] == frames.groups() and set(encoded["panels"]) == set(parent["inputs"]),
          "Inconsistent arrival reconstruction")
    for key, meta in encoded["panels"].items():
        check(all(meta[f] == parent["inputs"][key][f] for f in ("panel", "weight", "draw")),
              "Changed replay partition")
    hashes = dict(code=e1.sha256_file(Path(__file__)), module=e1.sha256_file(Path(memory.__file__)),
                  metrics=e1.sha256_file(ROOT/"analysis/mqr_jepa_intact_features.py"),
                  protocol=e1.sha256_file(PROTOCOL), encoded=e1.sha256_file(enc.OUTPUT),
                  pools=splits(encoded["panels"]))
    return encoded["panels"], hashes


class Regression:
    """Disjoint state by solve, prefix length and method. One instance per checkpoint."""

    def __init__(self):
        self.fits = {(j, k, m): memory.CommandFit() if m == "command" else memory.OnlineFit()
                     for j in range(2) for k in range(1, 6) for m in LEARN}

    def forecast(self, start: torch.Tensor, path: torch.Tensor, commands: torch.Tensor,
                 replan_slots: torch.Tensor) -> tuple[dict, dict]:
        """Input only the nominal path and its commands. Return all forecasts and pending updates."""
        n = len(start)-len(replan_slots)
        first = memory.Path(start[:n], path[:n], commands[:n])
        previous = {m: memory.Prior.store(first, m).select(replan_slots) for m in memory.MODES}
        history = (first.start.index_select(0, replan_slots), first.issued.index_select(0, replan_slots))
        forecasts, pending = {}, {}
        for j, sl in enumerate((slice(0, n), slice(n, None))):
            if j and not len(replan_slots):
                continue
            for k in range(1, 6):
                prefix = memory.Path(start[sl], path[sl, :k], commands[sl, :k])
                preds = [prefix.endpoint, prefix.start]
                for m in LEARN:
                    fit = self.fits[j, k, m]
                    if m == "command":
                        x = fit.inputs(prefix.start, prefix.issued, history if j else None)
                        p = fit.predict(prefix.start, x)
                        base = prefix.start
                    else:
                        x = memory.directions(prefix, m, previous[m] if j else None)
                        base = prefix.endpoint
                        p = memory.apply_readout(base, x, fit.coefficients()) if fit.count else base
                    preds.append(p)
                    pending[j, k, m] = (x, base)
                forecasts[j, k] = torch.stack(preds)
        return forecasts, pending

    def complete(self, pending: dict, observed: torch.Tensor, valid: torch.Tensor,
                 n_first: int) -> None:
        """Update all states only after predicting the whole batch."""
        for (j, k, m), (x, base) in pending.items():
            sl = slice(n_first, None) if j else slice(n_first)
            mask = valid[sl, k-1]
            if mask.any():
                self.fits[j, k, m].observe(x[mask], (observed[sl, k-1]-base)[mask])

    def state(self) -> dict:
        result = {}
        for (j, k, m), fit in self.fits.items():
            coef = fit.coefficients().cpu().numpy() if fit.count else np.array([])
            arrays = [a.cpu().numpy() for a in (fit.gram, fit.rhs) if a is not None]
            result[f"{j}_{k}_{m}"] = dict(n=fit.count, width=int(coef.size),
                                          bytes=8+sum(a.nbytes for a in arrays), stats=[digest(a) for a in arrays],
                                          coef=digest(coef) if m == "command" else coef.tolist())
        return result


def actor(model, z: torch.Tensor, goal: torch.Tensor, last: torch.Tensor, k: int) -> torch.Tensor:
    """Call the same frozen actor for each imagined or observed endpoint, with fixed history."""
    b, n, d = z.shape
    current = z.reshape(-1, d)
    target = goal.repeat(b, 1)
    prev = model.action_encoder(last[:, None])[:, -1].repeat(b, 1)
    intent = model.goal_intent(current, target, max(1, 5-k))
    return model.intent_actor.action_mean(current, intent, prev).reshape(b, n, -1)


def top1(predicted: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Fractional credit for tied nearest neighbors in one draw and time stratum."""
    x, y = predicted.astype(np.float64), actual.astype(np.float64)
    check(x.ndim == 3 and x.shape[1:] == y.shape and len(y) > 0, "Expected [methods,N,D] and [N,D]")
    # Omit the constant ||query||^2. Exactly equal target rows must get equal credit.
    distances = np.square(y).sum(1)[None, None, :] - 2*(x @ y.T)
    minima = distances == distances.min(-1, keepdims=True)
    return minima.diagonal(axis1=1, axis2=2)/minima.sum(2)


def score(model, forecasts: dict, data: dict, actual: torch.Tensor, live: np.ndarray,
          device: str) -> tuple[dict, dict]:
    """Per reached row errors [N,methods] and centered rank in matching cohorts."""
    goals = torch.as_tensor(data["goal"], device=device)
    commands = torch.as_tensor(data["commands"], device=device)
    fields, rank, discrepancy = {}, {}, []
    for (j, k), z in forecasts.items():
        rows = np.flatnonzero(data["plan"] == j)
        # All forecasts, even those we cannot score, are already fixed.
        valid = data["valid"][rows, k-1]
        ref = actual[rows, k-1]
        y = actor(model, torch.cat((z, ref[None])), goals[rows], commands[rows, k-1], k)
        if k < 5:
            delta = float((y[0]-commands[rows, k]).abs().max())
            check(delta < 1.e-4, "Actor failed to reproduce the nominal command")
            discrepancy.append(delta)
        if not valid.any():
            continue
        selected = rows[valid]
        pred, true = z.cpu().numpy()[:, valid], ref.cpu().numpy()[valid]
        act = y.cpu().numpy()[:, valid]
        values = dict(index=selected, plan=data["plan"][selected], k=np.full(len(selected), k, dtype=np.int8),
                      live=live[selected, k-1], contact=(data["contact"][selected, :k].sum(1) > 0),
                      source=data["sources"][selected],
                      z_mse=np.square(pred.astype(np.float64)-true).mean(2).T,
                      a_mse=np.square(act[:-1].astype(np.float64)-act[-1]).mean(2).T,
                      top1=top1(pred, true).T, forecast=pred.transpose(1, 0, 2), action=act.transpose(1, 0, 2))
        for name, a in values.items():
            fields.setdefault(name, []).append(a)
        rank[f"{j}_{k}"] = {m: spectrum(a) for m, a in zip((*METHODS, "observed"), (*pred, true), strict=True)}
    result = {name: np.concatenate(group, axis=0) for name, group in fields.items()}
    check(len(result["index"]) == data["valid"].sum() and all(np.isfinite(x).all() for x in result.values()),
          "Missing or nonfinite measurements")
    return result, dict(spectrum=rank, max_action_error=max(discrepancy))


def save_cache(key: str, data: dict, verify: bool) -> dict:
    path = CACHE/(key+".npz")
    hashes = {name: digest(x) for name, x in data.items()}
    if path.exists() or verify:
        with np.load(path, allow_pickle=False) as records:
            check({name: digest(records[name]) for name in records.files} == hashes, "Changed predictions")
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **data)
    return hashes


def evaluate(key: str, record: dict, model, regress: Regression, verify: bool, device: str) -> dict:
    data = enc.load(key, record)
    n, n_live = 100, record["replan"]
    check(len(data["start"]) == n+n_live, "Incomplete plan batch")
    start, path, cmd = (torch.as_tensor(data[field], device=device) for field in ("start", "path", "commands"))
    slots = torch.as_tensor(data["slots"][n:], device=device)
    forecasts, pending = regress.forecast(start, path, cmd, slots)
    identity = read(frames.DEV/frames.PANELS[record["panel"]][0]/f"{key}-identity.json")
    reached, live = masks(np.asarray(identity["trace"]["live_steps"]), data["plan"], data["slots"])
    check(np.array_equal(reached, data["valid"]) and np.array_equal(data["sources"][:n], identity["starts"])
          and np.array_equal(data["sources"][n:], data["sources"][data["slots"][n:]]), "Wrong cohort")
    actual = torch.as_tensor(data["observed"], device=device)
    values, report = score(model, forecasts, data, actual, live, device)
    hashes = save_cache(key, values, verify)
    if record["panel"] == "source":
        regress.complete(pending, actual, torch.as_tensor(reached, device=device), n)
    return dict(**report, arrays=hashes, count=len(values["k"]), panel=record["panel"],
                weight=record["weight"], draw=record["draw"])


def reduce(values: dict, mask: np.ndarray) -> dict:
    """Equal weight per measured row. No missing observations become zeros."""
    n = int(mask.sum())
    result = {"n": n}
    if n:
        for key in ("z_mse", "a_mse", "top1"):
            result[key] = dict(zip(METHODS, values[key][mask].mean(0).tolist(), strict=True))
    return result


def summarize(records: dict) -> dict:
    """Separate weight-level and macro diagnostics from the two primary endpoints."""
    result = {}
    for panel in frames.PANELS:
        by_weight = {}
        for w in TRAIN:
            data = {}
            for key, info in records.items():
                if info["panel"] != panel or info["weight"] != w:
                    continue
                with np.load(CACHE/(key+".npz"), allow_pickle=False) as archive:
                    for name in ("plan", "k", "live", "contact", "z_mse", "a_mse", "top1"):
                        a = archive[name]
                        check(digest(a) == info["arrays"][name], "Different scoring input")
                        data.setdefault(name, []).append(a)
            a = {k: np.concatenate(v) for k, v in data.items()}
            second = a["plan"] == 1
            endpoint, next_action = second & (a["k"] == 5), second & (a["k"] < 5) & a["live"]
            groups = {"endpoint": endpoint, "next_action": next_action}
            for name, mask in (("endpoint", endpoint), ("next_action", next_action)):
                for contact, suffix in ((True, "contact"), (False, "free")):
                    groups[name+"_"+suffix] = mask & (a["contact"] == contact)
            for j in range(2):
                for k in range(1, 6):
                    mask = (a["plan"] == j) & (a["k"] == k)
                    groups[f"{j}_{k}"] = mask
                    groups[f"{j}_{k}_live"] = mask & a["live"]
            by_weight[str(w)] = {name: reduce(a, which) for name, which in groups.items()}
        macro = {}
        for name in by_weight["0"]:
            if all(row[name]["n"] for row in by_weight.values()):
                macro[name] = {metric: {m: float(np.mean([row[name][metric][m] for row in by_weight.values()]))
                                        for m in METHODS} for metric in ("z_mse", "a_mse", "top1")}
        visual, motor = macro["endpoint"]["z_mse"], macro["next_action"]["a_mse"]
        result[panel] = dict(checkpoints=by_weight, macro=macro,
                             both_below_frozen=bool(visual["ring"] < visual["frozen"]
                                                    and motor["ring"] < motor["frozen"]))
    return result


@torch.inference_mode()
def main() -> None:
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--check-one", action="store_true")
    args = parser.parse_args()
    check(not (args.verify and args.check_one), "Select one operation")
    gpu = e1.bind_gpu()
    panels, sources = inputs()
    CACHE.mkdir(parents=True, exist_ok=True)
    states, records = {}, {}
    device = "cuda:0"
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            weights = e1.checkpoint(enc.HOME, "pusht", w)
            expected = e1.sha256_file(enc.HOME/"checkpoints"/weights)
            model = swm.wm.utils.load_pretrained(weights).eval().requires_grad_(False).to(device)
            regress = Regression()
            history = {}
            for label in frames.PANELS:
                for key, r in sorted(panels.items(), key=lambda item: item[1]["draw"]):
                    if r["weight"] != w or r["panel"] != label:
                        continue
                    check(r["checkpoint"] == expected, "Changed actor")
                    records[key] = evaluate(key, r, model, regress, args.verify, device)
                    if label == "source":
                        history[key] = regress.state()
                    print("Forecast", key, records[key]["count"], flush=True)
                    if args.check_one:
                        return
                frozen = regress.state()
                if label == "source":
                    states[str(w)] = dict(final=frozen, history=history)
                check(states[str(w)]["final"] == frozen, "Unexpected updating on held-out observations")
            del regress, model
            gc.collect()
            torch.cuda.empty_cache()
    check(len(records) == 54 and inputs()[1] == sources, "Partial or modified evaluation")
    frames.save(OUTPUT, dict(scope="retrospective_extra_visual_support", gpu=gpu, inputs=sources,
                             methods=list(METHODS), fits=states, panels=records), args.verify)
    frames.save(REPORT, dict(parent=e1.sha256_file(OUTPUT), diagnostics=summarize(records)), args.verify)
    print("Checked all", len(records), sum(v["count"] for v in records.values()), flush=True)


if __name__ == "__main__":
    main()
