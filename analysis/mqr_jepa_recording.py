"""Reconstruct UR5 decisions by whole-prefix CPU solves and score only archived submissions."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from analysis.mqr_jepa_predictor_content import spectrum
from experiments import mqr_jepa_recording as run

OUT = run.OUT / "scores.json"
GROUPS = {"stream": (80, 136), "validation": (80, 104), "legacy": (104, 122), "original": (122, 136)}
FORECASTS = ("f5", "f15", "f25")
METHODS = ("ring", "none", "last", "plane", "sum", "ema", "fifo", "no_error", "no_motion", "commands")
SUPPORT = 558


def encode(v: np.ndarray, mode: str, alteration: str = "") -> np.ndarray:
    """Independent real-matrix implementation of the chronological product."""
    if mode == "sum":
        return v.sum(axis=1).reshape(len(v), -1)
    if mode == "ema":
        total = np.zeros_like(v[:, 0])
        for j in range(5):
            total = .5*total + v[:, j]
        return total.reshape(len(v), -1)
    if mode == "fifo":
        return v.reshape(len(v), -1)
    if mode == "plane":
        z = 1. + 1.j * v
        result = (z/abs(z)).prod(axis=1)
        return np.stack([result.real, result.imag], axis=-1).reshape(len(v), -1)
    check(mode in ("ring", "last", "no_error", "no_motion", "commands", "no_jepa"), "Unknown chart")
    q = np.zeros((*v.shape[::2], 4))
    q[..., 0] = 1.
    order = [0, 2, 1, 3, 4] if alteration == "swap" else range(5)
    if mode == "last" or alteration == "reset":
        order = [4]
    for j in order:
        i, b, k = np.moveaxis(v[:, j], -1, 0)
        if mode in ("commands", "no_motion"):
            i = np.zeros_like(i)
        if mode in ("commands", "no_error", "no_jepa"):
            b = np.zeros_like(b)
        a = np.ones_like(i)
        matrix = np.stack([a, -i, -b, -k, i, a, -k, b, b, k, a, -i, k, -b, i, a],
                          axis=-1).reshape(*q.shape[:-1], 4, 4)
        q = (matrix @ q[..., None])[..., 0] / np.linalg.norm(matrix[..., 0], axis=-1, keepdims=True)
    check(np.max(abs((q*q).sum(-1)-1.)) < 1.e-12, "Non-unit history")
    return q.reshape(len(v), -1)


def scale(x: np.ndarray, fit: np.ndarray) -> np.ndarray:
    avg = fit.mean(0)
    denominator = max(np.linalg.norm(fit - avg)/np.sqrt(len(fit)), 1.e-10)
    return (x - avg) / np.maximum(denominator, np.linalg.norm(x-avg, axis=1, keepdims=True)/3.)


def events(data: dict, n: int) -> np.ndarray:
    z = data["z"][:, :6]
    errors = z[:, 1:] - data["one_step"]
    command = data["raw"][:, :25].reshape(len(z), 5, 10)
    repeat = np.tile(command, (1, 1, (z.shape[-1]+9)//10))[:, :, :z.shape[-1]]
    seq = np.stack([z[:, 1:]-z[:, :-1], errors, repeat], axis=-1)
    flat = seq[:n].reshape(5*n, z.shape[-1], 3)
    return .35 * np.tanh((seq - flat.mean(0)) / flat.std(0).clip(1.e-7))


def task_features(data: dict, task: str, n: int) -> tuple:
    current, actions = data["z"][:, 5], data["raw"]
    if task == "policy":
        goal = data["z"][:, 10]
        parts = [current, goal, goal-current, actions[:, 20:25].reshape(len(current), 10), actions[:, 24]]
        y = actions[:, 25:]
        size = np.linalg.norm(y, axis=-1).max(-1)
        middle = np.median(size[:n])
        cap = float(middle + 6.*1.4826*np.median(abs(size[:n]-middle)))
        y = (y * np.minimum(1., cap/np.maximum(1.e-30, size))[:, None, None]).reshape(len(y), -1)
    else:
        k = FORECASTS.index(task)*2+1
        path = actions[:, 25:25+5*k]
        parts = [current, data["context"][:, k-1]-current, path.sum(1), path.reshape(len(current), -1)]
        y = data["z"][:, 5+k]
        cap = None
    return [scale(x, x[:n]) for x in parts], y, cap


def inputs(terms: list, v: np.ndarray, mode: str, n: int) -> dict:
    visible = [x for j, x in enumerate(terms) if mode != "no_jepa" or j != 1]
    base = np.concatenate(visible, axis=1)/np.sqrt(len(visible))
    if mode == "none":
        return {"online": base}
    value = encode(v, mode)
    alternative = {k: encode(v, mode, k) for k in ("swap", "reset")} if mode == "ring" else {}
    return {k: np.column_stack([base*np.sqrt(.85), scale(code, value[:n])*np.sqrt(.15)])
            for k, code in {"online": value, **alternative}.items()}


def covariance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return .5 * (a @ b.T + np.exp(cdist(a, b, "sqeuclidean") * -.5))


def full_prefix(inputs0: dict, target: np.ndarray, current: np.ndarray | None,
                ids: np.ndarray, start: int) -> dict:
    """Each fit solves on the whole earlier prefix with a separate CPU solver."""
    n = int((ids < start).sum())
    mt = target[:n].mean(0)
    correct = target - mt
    wrong, motion = correct.copy(), correct.copy()
    x = inputs0["online"]
    # Every row is separately encoded with fixed support statistics. Only use
    # the causal submatrices of this row-wise similarity table at inference.
    k = covariance(x, x)
    k[np.diag_indices_from(k)] += .05
    changed = {key: covariance(a[n:], x) for key, a in inputs0.items() if key != "online"}
    prior = solve(k[:n, :n], correct[:n], assume_a="pos", check_finite=True)
    old = k[n:, :n] @ prior + mt
    res = {"frozen": old}
    for j in range(start, int(ids[-1])+1, 4):
        rows = np.flatnonzero((ids >= j) & (ids < j+4))
        pos = rows[0]
        sel = rows-n
        check(np.array_equal(rows, np.arange(pos, pos+len(rows))) and len(np.unique(ids[rows])) == 4,
              "Invalid stream batch")
        bridge = solve(k[:pos, :pos], k[:pos, rows], assume_a="pos", check_finite=True).T
        for suffix, label in (("online", correct), ("wrong", wrong), ("wrong_change", motion)):
            if suffix == "wrong_change" and current is None:
                continue
            res.setdefault(suffix, np.empty_like(old))[sel] = bridge @ label[:pos] + mt
        res.setdefault("mean", np.empty_like(old))[sel] = old[sel] + target[:pos].mean(0) - mt
        if changed:
            alpha = solve(k[:pos, :pos], correct[:pos], assume_a="pos", check_finite=True)
            for suffix, kernels in changed.items():
                res.setdefault(suffix, np.empty_like(old))[sel] = kernels[sel, :pos] @ alpha + mt
        largest = max(np.count_nonzero(ids[rows] == z) for z in range(j, j+4))
        other = rows[(np.arange(len(rows))-largest) % len(rows)]
        check((ids[rows] != ids[other]).all() and set(rows) == set(other), "Incorrect negative pairs")
        wrong[rows] = correct[other]
        if current is not None:
            motion[rows] = current[rows] + correct[other] - current[other]
    return res


def verify(task: str, data: dict, raw: dict, log: dict, start: int = 80) -> dict:
    """Rebuild all variants and check complete temporal coverage against the saved arrays."""
    ids = data["starts"][:, 0].astype(int)
    n = int((ids < start).sum())
    v = events(data, n)
    terms, y, limit = task_features(data, task, n)
    check((log["limit"] is None if limit is None else abs(log["limit"]-limit) < 1.e-12),
          "Different action scale")
    methods = METHODS if task == "policy" else (*METHODS, "no_jepa")
    check(tuple(run.methods(task)) == methods and set(raw) == set(run.names(task))
          and set(log["logs"]) == set(methods), "Incomplete arms")
    errors = {}
    for mode in methods:
        features = inputs(terms, v, mode, n)
        shams = ("mean", "swap", "reset", "wrong")
        changes = data["z"][:, 5] if mode == "ring" and task != "policy" else None
        if changes is not None:
            shams = (*shams, "wrong_change")
        reference = full_prefix(features, y, changes, ids, start)
        aliases = {mode: "online", mode+"_fixed": "frozen"}
        if mode == "ring":
            aliases.update({k: k for k in shams})
        receipt = log["logs"][mode]
        check(len(receipt["rounds"]) == (int(ids[-1])+1-start)//4 and
              receipt["width"] == features["online"].shape[-1], "Training metadata drift")
        for j, step in enumerate(receipt["rounds"]):
            rows = np.flatnonzero(ids//4 == start//4+j)
            check(step["batch"] == j and step["support"] == rows[0] and step["rows"] == len(rows)
                  and step["issued"] == {k: digest(raw[k][rows-n]) for k in aliases},
                  "Missing or mistimed output")
            if j == 0:
                for key in aliases:
                    if key not in ("reset", "swap"):
                        check(np.allclose(raw[key][rows-n], raw[mode][rows-n], atol=1.e-11, rtol=1.e-11),
                              "First decision precedes any adaptation")
        for name, ref in aliases.items():
            error = float(np.max(abs(reference[ref] - raw[name])))
            check(error < 1.e-8, "Failed independent UR5 fit "+name+" "+str(error))
            errors[name] = error
    check(set(errors) == set(raw), "Unverified prediction")
    return errors

def correspondence(a: np.ndarray, y: np.ndarray, current: np.ndarray, ids: np.ndarray) -> tuple:
    """Within a four-episode batch, compare each prediction with all other episodes and a hard pair."""
    check(a.shape == y.shape and a.ndim == 2 and len(current) == len(ids) == len(a)
          and len(np.unique(ids)) >= 2, "Invalid correspondence batch")
    own = ids[:, None] == ids[None, :]
    similarity = cdist(current, current, "sqeuclidean")
    similarity[own] = np.inf
    peer = similarity.argmin(1)
    product = ((a-a[peer]) * (y-y[peer])).sum(1)
    assignment = .5 + .5 * np.sign(np.where(abs(product) <= 1.e-12, 0., product))
    distances = cdist(a, y, "sqeuclidean")
    actual = distances.diagonal().copy()
    distances[own] = np.inf
    return assignment, (actual + 1.e-12 < distances.min(axis=1)).astype(float)


def metrics(a: np.ndarray, y: np.ndarray, z: np.ndarray, ids: np.ndarray, task: str) -> dict:
    """Per-window errors, pair assignment and sample retrieval at an identical horizon and camera."""
    visual = task != "policy"
    now = z[:, 5]
    p = a - now if visual else a
    delta = y - now if visual else y
    values = dict(mse=np.square(a-y).mean(-1), energy=np.square(p).mean(-1))
    if visual:
        candidates = z[:, [4, 6, 8, 10]]
        distance = np.square(a[:, None] - candidates).mean(-1)
        slot = FORECASTS.index(task)+1
        values["time"] = (distance[:, slot] < np.delete(distance, slot, axis=1).min(1)).astype(float)
    else:
        def total(u):
            return u.reshape(-1, 25, 2).sum(1)
        values["total_mse"] = np.square(total(a)-total(y)).mean(1)
        values["first5"] = np.square(a[:, :10]-y[:, :10]).mean(1)
        values["step_change"] = np.square(np.diff(a.reshape(-1, 25, 2), axis=1)).mean((1, 2))
    for suffix, x, truth in (("", a, y), ("_change", p, delta)):
        if suffix and not visual:
            continue
        together = [correspondence(x[ids//4 == i], truth[ids//4 == i], now[ids//4 == i], ids[ids//4 == i])
                    for i in np.unique(ids//4)]
        values["pair"+suffix], values["retrieve"+suffix] = map(np.concatenate, zip(*together))
    mean = run.prior.prior.by_episode
    return {key: mean(value, ids).tolist() for key, value in values.items()}


def spread(a: np.ndarray, truth: np.ndarray, z: np.ndarray, lower: int, upper: int,
           ids: np.ndarray, task: str) -> dict:
    mask = (ids >= lower) & (ids < upper)
    result = {}
    for suffix, offset in (("", 0.), ("_change", z[:, 5])):
        if suffix and task == "policy":
            continue
        x, y = (a-offset)[mask], (truth-offset)[mask]
        actual = spectrum(y)
        projected = spectrum(x)
        result["rank"+suffix] = projected["rank"]
        result["truth_rank"+suffix] = actual["rank"]
        result["variance"+suffix] = (projected["rms"]/max(1.e-12, actual["rms"]))**2
    return result


def past(label: str, parts: dict, saved: dict) -> dict:
    """Recover earlier fixed plans and weighted FIFO results from their own archived arrays."""
    robust = read(run.older.exp.OUTPUT)
    values = {k: [] for k in ("direct", "old_ring", "old_fifo", "old_both_fifo")}
    for group, (lo, hi) in run.prior.signed.REGIMES.items():
        split = "validation" if group == "validation" else "test"
        spec = saved[split]["arrays"]
        old = run.prior.fit.retrieve(run.prior.CACHE/f"{split}-{label}.npz", spec)
        values["direct"].append(inverse_transform(old[group+"__frozen"], parts[split]["statistics"]).astype(float))
        other = run.older.load(label+"-"+group, robust["cells"][label]["groups"][group])
        starts = parts[split]["starts"]
        check(np.array_equal(starts[(starts[:, 0] >= lo) & (starts[:, 0] < hi)], other["ids"]),
              "Mismatched robust imitation records")
        for key, mode, treatment in (("old_ring", "ring", "robust"), ("old_fifo", "fifo", "robust"),
                                      ("old_both_fifo", "fifo", "both")):
            values[key].append(other[mode][run.older.ARMS.index(treatment)])
    return {k: np.concatenate(v).reshape(-1, 50) for k, v in values.items()}


def visual_baselines(data: dict) -> dict:
    """The archived support-only regression accepts the same causal prediction trajectory."""
    from mqr.jepa.conditional_readout import design

    current, u = data["z"][:, 5], data["raw"][:, 25:]
    src = data["context"][:, [0, 2, 4]]
    target = data["z"][:, [6, 8, 10]]
    x = design(current, u, src)
    fitted = run.parent.refit(x[:SUPPORT], target[:SUPPORT], x[SUPPORT:])
    return {task: dict(direct=src[SUPPORT:, j], hold=current[SUPPORT:],
                      support_mean=np.tile(current[:SUPPORT].mean(0), (len(current)-SUPPORT, 1)),
                      old_ridge=fitted[:, j]) for j, task in enumerate(FORECASTS)}


def score(label: str, parts: dict, previous: dict, records: dict) -> dict:
    data = {name: np.concatenate([parts[s][name] for s in ("support", "validation", "test")]).astype(float)
            for name in ("z", "raw", "one_step", "context", "starts")}
    starts = data["starts"].astype(int)
    check(len(starts) == 909 and np.array_equal(np.lexsort((starts[:, 1], starts[:, 0])), np.arange(909))
          and np.array_equal(np.unique(starts[:, 0]), np.arange(136))
          and np.count_nonzero(starts[:, 0] < 80) == SUPPORT, "Wrong chronological panel")
    ids = starts[SUPPORT:, 0]
    z = data["z"][SUPPORT:]
    baseline = visual_baselines(data)
    baseline["policy"] = dict(zero=np.zeros((len(z), 50)), **past(label, parts, previous))
    details = {}
    for task in run.HEADS:
        record = records[task]
        outputs = run.prior.fit.retrieve(run.CACHE/f"{label}-{task}.npz", record["arrays"])
        errors = verify(task, data, outputs, record)
        if task == "policy":
            truth = data["raw"][SUPPORT:, 25:].reshape(len(z), 50)
        else:
            truth = z[:, 6 + 2*FORECASTS.index(task)]
        methods = {**outputs, **baseline[task]}
        rows = {name: metrics(a, truth, z, ids, task) for name, a in methods.items()}
        spectra = {name: {key: spread(a, truth, z, lo, hi, ids, task) for key, (lo, hi) in GROUPS.items()}
                   for name, a in methods.items()}
        details[task] = dict(error=errors, rows=rows, spectra=spectra)
        print("Rebuilt recorded decisions", label, task, flush=True)
    return dict(episodes=np.unique(ids).tolist(), counts=np.unique(ids, return_counts=True)[1].tolist(),
                tasks=details)


def compare(delta: np.ndarray) -> dict:
    """Summarize fixed-path swings in correlated four-episode batches, without a population test."""
    if delta.shape != (56,) or not np.isfinite(delta).all():
        raise ValueError("Expected 56 episode differences")
    blocks = delta.reshape(14, 4).mean(1)
    pick = np.random.default_rng(52783).integers(14, size=(10000, 14))
    return dict(gain=float(delta.mean()), interval=np.quantile(blocks[pick].mean(1), [.025, .975]).tolist(),
                by_batch=blocks.tolist(), wins=int((delta > 1.e-12).sum()),
                losses=int((delta < -1.e-12).sum()), positive_batches=int((blocks > 1.e-12).sum()))


def pool(panels: list, task: str) -> dict:
    cells = [p["tasks"][task] for p in panels]
    rows = {k: {key: np.mean([cell["rows"][k][key] for cell in cells], axis=0) for key in value}
            for k, value in cells[0]["rows"].items()}
    aggregates = {}
    for group, (lo, hi) in GROUPS.items():
        stats = {}
        for k, values in rows.items():
            stats[k] = {key: float(v[lo-80:hi-80].mean()) for key, v in values.items()}
            for key in cells[0]["spectra"][k][group]:
                stats[k][key] = float(np.mean([cell["spectra"][k][group][key] for cell in cells]))
        for row in stats.values():
            for key in (("mse", "total_mse", "first5") if task == "policy" else ("mse",)):
                row["relative_"+key] = row[key]/stats["zero" if task == "policy" else "hold"][key]
        aggregates[group] = stats
    errors = {k: v["mse"] for k, v in rows.items()}
    pair = "pair" if task == "policy" else "pair_change"
    deltas = {k: compare(v-errors["ring"]) for k, v in errors.items() if k != "ring"}
    deltas["interaction"] = compare(errors["ring_fixed"]-errors["ring"]-errors["none_fixed"]+errors["none"])
    deltas["assignment"] = compare(rows["ring"][pair]-rows["ring_fixed"][pair])
    stream = aggregates["stream"]
    verify_positive = ("wrong", "mean", "ring_fixed") + (() if task == "policy" else ("wrong_change",))
    controls = all(deltas[k]["gain"] > 0. for k in verify_positive)
    assignment = (stream["ring"][pair] > .5 and deltas["assignment"]["gain"] > 0. if task != "policy"
                  else deltas["assignment"]["gain"] >= 0.)
    memory = all(deltas[k]["gain"] > 0. for k in ("none", "last", "swap", "reset"))
    structure = memory and all(deltas[k]["gain"] > 0. for k in ("plane", "sum", "ema", "fifo"))
    return dict(groups=aggregates, advantages=deltas, criteria=dict(controls=controls, content=controls and assignment,
                                                                   history=memory, alternatives=structure))


def audit(verify_only: bool) -> None:
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    spec = run.design(gpu)
    manifest = read(run.OUT/"submitted.json")
    check(spec == read(run.OUT/"design.json") and manifest["design"] == run.sha(run.OUT/"design.json")
          and set(manifest["cells"]) == {f"{v}-s{w}" for v in run.prior.VIEWS for w in TRAIN},
          "Changed or missing archive")
    sources, previous = run.parent.inventory()
    panels = {}
    for v in run.prior.VIEWS:
        for w in TRAIN:
            name = f"{v}-s{w}"
            data = run.prior.load(gpu, v, w, sources)
            panels[name] = score(name, data, previous[name], manifest["cells"][name])
    check(all(p["episodes"] == list(range(80, 136)) and p["counts"] == panels["image-s0"]["counts"]
              for p in panels.values()), "Unpaired episode weights")
    result = {}
    for view in ("both", *run.prior.VIEWS):
        subset = [p for k, p in panels.items() if view == "both" or k.startswith(view+"-")]
        result[view] = {task: pool(subset, task) for task in run.HEADS}
    old = read(run.parent.OUT)["summary"]["both"]["original"]
    for j, task in enumerate(FORECASTS):
        for a, b in (("direct", "frozen"), ("hold", "hold"), ("old_ridge", "fit_frozen")):
            check(abs(old["visual"][b]["mse"][j] -
                      result["both"][task]["groups"]["original"][a]["mse"]) < 1.e-10,
                  "Earlier forecast differs")
    check(abs(old["action"]["frozen"]["relative"]["step_mse"] -
              result["both"]["policy"]["groups"]["original"]["direct"]["relative_mse"]) < 1.e-10,
          "Direct imitation reference drift")
    check(manifest == read(run.OUT/"submitted.json") and spec == run.design(gpu), "Archive changed")
    run.save(OUT, dict(submitted=run.sha(run.OUT/"submitted.json"), panels=panels, summary=result), verify_only)
    print("Verified online UR5 panels", len(panels), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    audit(parser.parse_args().verify)
