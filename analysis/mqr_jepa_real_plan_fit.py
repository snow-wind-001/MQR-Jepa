"""Independently reconstruct episode-prefix readouts and score previously issued plans."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis import mqr_jepa_real_plan_precision as precision
from experiments import mqr_jepa_real_plan_fit as run

e1, build, robust = run.e1, run.build, run.robust
OUT = build.BASE/"scores.json"
REFS = ("fifo", "frozen")
PRIMARY = "multi_ring"
PORTS = ("swap", "reset", "off")


def summarize(x: np.ndarray, g: np.ndarray, z: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Read successive visual steps, accumulating progress from the initial observation."""
    q = g.astype(float)-x
    d = np.linalg.norm(q, axis=1)
    rows = []
    previous = x.astype(float)
    for idx in range(5):
        p = z[:, idx].astype(float)-x
        speed = np.linalg.norm(z[:, idx]-previous, axis=1)
        previous = z[:, idx].astype(float)
        a = u[:, idx].astype(float).reshape(-1, 5, 2).sum(1)/5.
        w = 2.*np.einsum("ij,ij->i", q, p)/np.maximum(1.e-12, d*d+np.square(p).sum(1))
        rows.append(np.column_stack((a, w, speed/np.maximum(1.e-12, speed+d))))
    return np.stack(rows, 1)


def extras(items: dict, plans: dict, history: np.ndarray) -> dict:
    h = items["observed"]
    n = len(h)
    modes = {}
    for k in build.ARMS:
        z, a = plans[k+"_z"], plans[k+"_actions"]
        check(z.shape == (n, 5, 192) and a.shape == (n, 5, 10)
              and np.array_equal(a[:, 0], plans["frozen_actions"][:, 0]), "Wrong proposal blocks")
        modes[k] = summarize(h[:, -1], items["goal"], z, a).reshape(n, 20)
    check(np.array_equal(modes["off"], modes["frozen"]), "Different no-increment trajectory")
    main = modes[PRIMARY].reshape(n, 5, 4)
    past = summarize(h[:, 0], h[:, 5], h[:, 1:], items["past"])
    modes.update(actor=main[:, :, :2].reshape(n, 10), visual=main[:, :, 2:].reshape(n, 10),
                 average=main.mean(1), final=main[:, 4], commands=history[:, :-5].reshape(n, 40),
                 measured=past.reshape(n, 20))
    return modes


def train(dx: np.ndarray, u: np.ndarray, i: np.ndarray, ext: dict,
          diagnostics: list | None = None) -> tuple:
    """Weighted augmented least squares. No normal equations from the GPU implementation."""
    w0, _ = robust.weights(u)
    endpoint = robust.solve(dx, u.sum(1), w0)
    past, y = u[i-1, -5:], u[i]
    w, _ = robust.weights(np.concatenate([past, y], 1))
    x = np.column_stack([np.ones(len(y)), y.mean(1), past.reshape(len(y), 10)])
    y0 = (y-y.mean(1, keepdims=True)).reshape(len(y), 50)
    base = robust.solve(x, y0, w)
    root = np.sqrt(w)[:, None]
    error = (y0-x@base)*root
    heads = {}
    for name, xtra in ext.items():
        z = xtra*root
        remove = np.linalg.lstsq(x*root, z, rcond=1.e-12)[0]
        r = z-(x*root)@remove
        if name == "measured" and diagnostics is not None:
            # Use the same numerical boundary for just the two nearly redundant
            # columns, after independently checking the projection itself.
            p = precision.measured_projection(u, i, ext, remove, r)
            r[:, precision.DUPLICATES] = p.weighted[:, precision.DUPLICATES]
            remove[:, precision.DUPLICATES] = p.remove[:, precision.DUPLICATES]
            diagnostics.append(dict(windows=len(i), ratios=p.ratios, gap=p.gap))
        r[:, (r*r).sum(0) <= 1.e-20*(z*z).sum(0)] = 0.
        # Equilibrate before the augmented solve. Keep a relative diagonal
        # penalty of exactly one even for almost collinear history features.
        scales = np.linalg.norm(r, axis=0)
        scales[scales == 0.] = 1.
        inc = np.linalg.lstsq(np.vstack([r/scales, np.eye(r.shape[1])]),
                              np.vstack([error, np.zeros((r.shape[1], 50))]),
                              rcond=None)[0]/scales[:, None]
        heads[name] = (remove, inc)
    return endpoint, base, heads


def infer(head: tuple | None, dx: np.ndarray, past: np.ndarray, ext: dict, on: bool) -> dict:
    n = len(dx)
    if head is None:
        return {k: np.zeros((n, 25, 2))
                for k in ("admitted", "fifo", *ext, *("test_"+m for m in PORTS))}
    end, base, heads = head
    mean = dx@end/25.
    x = np.column_stack([np.ones(n), mean, past.reshape(n, 10)])
    shape = x@base
    out = {"fifo": shape}
    for name in (*heads, *("test_"+m for m in PORTS)):
        remove, inc = heads[PRIMARY if name.startswith("test_") else name]
        out[name] = shape+(ext[name.removeprefix("test_")]-x@remove)@inc
    out["admitted"] = out[PRIMARY if on else "fifo"]
    return {k: robust.old.normalize(v.reshape(n, 25, 2))+mean[:, None] for k, v in out.items()}


def compare(a: dict, b: dict) -> float:
    check(set(a) == set(b) and all(a[k].shape == b[k].shape for k in a), "Different arms")
    err = float(max(np.max(np.abs(v-b[k])) for k, v in a.items()))
    check(err < 1.e-9 and all(np.max(np.abs(v.sum(1)-b["fifo"].sum(1))) < 1.e-10 for v in b.values()),
          f"Unmatched per-step fit {err}")
    return err


def eligible(log: list[list[float]]) -> bool:
    if len(log) < 10:
        return False
    y = np.array(log[-5:])
    return bool(np.all((y[:, 2:] < y[:, :2]).sum(0) >= 4)
                and np.all(y[:, 2].mean() <= .99*y[:, :2].mean(0)))


def replay(src: dict, ext: dict, issued: dict, entry: dict, diagnostics: list) -> tuple:
    """Check prefix availability and all 20 post-batch updates without evaluating held data."""
    u = src["raw"][:, :25]
    dx = src["z"][:, 5].astype(float)-src["z"][:, 0]
    ids = src["starts"]
    i = np.flatnonzero(ids[:, 1])
    check(len(i) == 478 and (ids[i, 0] == ids[i-1, 0]).all()
          and (ids[i, 1]-ids[i-1, 1] == 25).all()
          and np.array_equal(u[i], src["raw"][i-1, 25:])
          and np.array_equal(src["frames"][i, :6], src["frames"][i-1, 5:])
          and np.array_equal(src["z"][i, :6], src["z"][i-1, 5:])
          and entry["columns"] == {k: v.shape[1] for k,v in ext.items()},
          "Changed training pairs or feature counts")
    log, head, worst = [], None, 0.
    for k, update in zip(range(20), entry["updates"], strict=True):
        finished = ids[:, 0] < 4*k
        seen = finished[i]
        batch = (ids[i, 0]//4 == k)
        if k:
            head = train(dx[finished], u[finished], i[seen], {m: z[seen] for m,z in ext.items()},
                         diagnostics)
        active = eligible(log)
        q = i[batch]
        estimate = infer(head, dx[q], u[q-1, -5:], {m: z[batch] for m,z in ext.items()}, active)
        current = {m: x[batch] for m,x in issued.items()}
        worst = max(worst, compare(estimate, current))
        done = ids[:, 0] < 4*(k+1)
        check({a:b for a,b in update.items() if a != "errors"} ==
              dict(on=active, windows=len(q), batch=k, completed=int(done.sum()), eligible=int(done[i].sum()),
                   submitted={name: digest(v) for name,v in current.items()}),
              "Admission, order or prefix size changed")
        values = []
        for name in (*REFS, PRIMARY):
            error = np.square(current[name]-u[q])
            mse = float(np.mean([error[ids[q, 0] == h].mean() for h in np.unique(ids[q, 0])]))
            check(abs(mse-update["errors"][name]) < 1.e-14, "Incorrect past outcome")
            values.append(mse)
        log.append(values)
    check(entry["frozen"] == eligible(log), "Gate changed after support")
    return train(dx, u, i, ext, diagnostics), worst


def proposals(label: str, receipt: dict, ref: dict, rows: dict, baseline: dict) -> tuple:
    view, w = label.split("-s")
    data = build.parent.load(os.environ["CUDA_VISIBLE_DEVICES"], view, int(w), ref)
    items = build.histories(data)
    src = data["support"]
    i = np.flatnonzero(src["starts"][:, 1])
    result, errors = {}, {}
    check(set(receipt["plans"]) == set(build.GROUPS), "Incomplete issued series")
    for key in build.GROUPS:
        query = items[key]
        paths = run.inputs(label, key, query, rows[key])
        issued = build.fit.retrieve(run.retained(label, key), receipt["plans"][key])
        check(np.array_equal(issued.pop("ids"), query["ids"]), "Window id mismatch")
        if key == "support":
            check(np.array_equal(query["ids"], src["starts"][i])
                  and np.array_equal(query["observed"], src["z"][i-1, :6])
                  and np.array_equal(query["past"], src["actions"][i-1, :5])
                  and np.array_equal(query["goal"], src["z"][i-1, 10]),
                  "Incorrect support decision boundary")
            ext = extras(query, paths, src["raw"][i-1, :25])
            ext["measured"] = precision.matched_means(query["past"], ext["measured"])
            errors["projection"] = []
            head, errors[key] = replay(src, ext, issued, receipt, errors["projection"])
            # A separate diagnostic removes both near-copies. The originally
            # submitted comparison, its gate, and all other outputs stay intact.
            dx = src["z"][:, 5].astype(float)-src["z"][:, 0]
            u = src["raw"][:, :25]
            trimmed = {"measured_trim": precision.without_duplicates(ext["measured"])}
            clean = train(dx, u, i, trimmed)
            model = run.policy.train(torch.as_tensor(src["starts"], device=run.DEVICE),
                                     run.value(dx), run.value(u),
                                     {k: run.value(v) for k, v in trimmed.items()})
            continue
        obs = data["validation" if key == "validation" else "test"]
        lo, hi = build.parent.signed.REGIMES[key]
        keep = (obs["starts"][:, 0] >= lo) & (obs["starts"][:, 0] < hi)
        check(np.array_equal(query["ids"], obs["starts"][keep])
              and np.array_equal(query["observed"], obs["z"][keep, :6])
              and np.array_equal(query["past"], obs["actions"][keep, :5])
              and np.array_equal(query["goal"], obs["z"][keep, 10]), "Wrong historical input or goal")
        history = obs["actions"][keep, :5].astype(float).reshape(-1, 25, 2)
        history = history*src["statistics"][1]+src["statistics"][0]
        ext = extras(query, paths, history)
        ext["measured"] = precision.matched_means(query["past"], ext["measured"])
        dx = query["goal"].astype(float)-query["observed"][:, 5]
        errors[key] = compare(infer(head, dx, history[:, -5:], ext, receipt["frozen"]), issued)
        old = robust.load(label+"-"+key, baseline["groups"][key])["fifo"][5]
        check(np.max(np.abs(issued["fifo"]-old)) < 1.e-10, "Historical baseline changed")
        trimmed = precision.without_duplicates(ext["measured"])
        velocity = run.value(dx)@model.endpoint/25.
        raw = run.policy.design(velocity, run.value(history[:, -5:]))
        inc = model.increments["measured_trim"].apply(raw, run.value(trimmed))
        fitted = velocity[:, None]+run.policy.centered((raw@model.baseline+inc).reshape(-1, 25, 2))
        # Keep the two fully independent solves strict on the clean control.
        v = dx@clean[0]/25.
        x = np.column_stack([np.ones(len(v)), v, history[:, -5:].reshape(len(v), 10)])
        remove, coef = clean[2]["measured_trim"]
        adjustment = x@clean[1]+(trimmed-x@remove)@coef
        other = robust.old.normalize(adjustment.reshape(-1, 25, 2))+v[:, None]
        issued["measured_trim"] = fitted.cpu().numpy()
        delta = float(np.max(np.abs(issued["measured_trim"]-other)))
        check(delta < 1.e-10 and np.max(np.abs(other.sum(1)-old.sum(1))) < 1.e-10,
              "Clean history reconstruction failed")
        errors[key+"_trim"] = delta
        errors[key+"_removed_effect"] = float(np.max(np.abs(issued["measured_trim"]-issued["measured"])))
        result[key] = (query["ids"], dict(issued, zero=np.zeros_like(old)))
    return result, errors


def pooled(records: list[dict]) -> dict:
    ids = records[0]["episodes"]
    check(all(e["episodes"] == ids and e["windows"] == records[0]["windows"] for e in records),
          "Camera comparison changed episodes")
    means, metrics = {}, {}
    for name, fields in records[0]["methods"].items():
        means[name] = {k: np.mean([r["methods"][name][k] for r in records], 0)
                       for k in fields if k != "maximum"}
    for name, fields in means.items():
        metrics[name] = dict(mean={k: float(v.mean()) for k,v in fields.items()},
                             relative={k: float(fields[k].mean()/means["zero"][k].mean())
                                       for k in ("step", "shape", "total", "first", "first5")})
    n = len(ids)
    draws = np.random.default_rng(46273).integers(n, size=(10000, n))
    comparison = {}
    for control in REFS:
        diff = means[control]["step"]-means[PRIMARY]["step"]
        zero = means["zero"]["step"]
        delta = diff[draws].mean(1)/zero[draws].mean(1)
        report = dict(net_lower=float(diff.mean()/zero.mean()), wins=int((diff > 0).sum()),
                      losses=int((diff < 0).sum()), raw=diff.tolist(),
                      ci=np.quantile(delta, [.025,.975]).tolist())
        if n == 14:
            flips = np.arange(1 << n)[:, None] >> np.arange(n)
            signs = (flips & 1)*2-1
            tol = 1.e-12*np.abs(diff).sum()
            report["p"] = float((np.abs(signs@diff) >= abs(diff.sum())-tol).mean())
        comparison[control] = report
    if n == 14:
        a,b = sorted(REFS, key=lambda k: comparison[k]["p"])
        comparison[a]["holm"] = min(1., 2.*comparison[a]["p"])
        comparison[b]["holm"] = max(comparison[a]["holm"], comparison[b]["p"])
    return dict(episodes=ids, windows=records[0]["windows"], arms=metrics, comparisons=comparison)


def audit(verify: bool) -> None:
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    spec = build.BASE/"readout_design.json"
    check(read(spec) == dict(gpu=gpu, code=run.versions(), comparisons=list(run.GATES)),
          "Unknown plan study")
    ref, inputs, old = run.inventory(gpu)
    issued = read(run.OUT)
    check(issued["design"] == e1.sha256_file(spec) and set(issued["panels"]) == set(inputs),
          "Incomplete plan submissions")
    all_plans, errors = {}, {}
    for label, receipt in issued["panels"].items():
        all_plans[label], errors[label] = proposals(label, receipt, ref, inputs[label], old[label])
        print("Replayed command prefix", label, flush=True)
    cells, scores = {k: {} for k in all_plans}, {}
    for key in build.parent.signed.REGIMES:
        truth = ref["validation" if key == "validation" else "test"]
        for label, groups in all_plans.items():
            ids, pred = groups[key]
            lo, hi = build.parent.signed.REGIMES[key]
            use = (truth["starts"][:, 0] >= lo) & (truth["starts"][:, 0] < hi)
            y = truth["raw"][use, 25:]
            for name, a in pred.items():
                if name == "zero":
                    continue
                b = pred["fifo"]
                step = (np.square(a-y)-np.square(b-y)).mean((1, 2))
                shape = (np.square(robust.old.normalize(a-y))-
                         np.square(robust.old.normalize(b-y))).mean((1, 2))
                check(np.max(np.abs(step-shape)) < 1.e-14, "Change beyond time allocation")
            cells[label][key] = robust.old.score(key, ids, pred, truth)
        scores[key] = pooled([v[key] for v in cells.values()])
        archived = read(robust.OUTPUT)["summary"][key]["methods"]["fifo_both"]["ratio"]
        check(all(abs(x-scores[key]["arms"]["fifo"]["relative"][k]) < 1.e-10
                  for k,x in archived.items()), "Archive drift in normalized FIFO errors")
    build.save(OUT, dict(sources=dict(issued=e1.sha256_file(run.OUT), script=e1.sha256_file(Path(__file__)),
                                     projection=e1.sha256_file(Path(precision.__file__))),
                         errors=errors, cells=cells, summary=scores), verify)
    print("Verified plan errors", len(cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    audit(parser.parse_args().verify)
