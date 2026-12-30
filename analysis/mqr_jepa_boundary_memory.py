"""Independent trigonometric regression, command closure and causal replay checks."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_late_control as late
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_boundary_memory as run

OUTPUT = run.frames.OUT/"boundary_memory.json"
ADDENDUM = ROOT/"analysis/mqr_jepa_boundary_check_protocol.md"
ARMS = ("frozen", "visual", "last", "mean", "ema", "three", "harmonic", "swap", "both",
        "fifo", "history", "imagined", "first", "mute", "swap_at_read", "dynamic")


def basis(name: str) -> np.ndarray:
    """Rows of the analysis operator by direct evaluation at the five time indices."""
    t = np.arange(4, -1, -1)*(2*np.pi/5.)
    q = np.stack([np.ones(5)/np.sqrt(5.), *[f(k*t)*np.sqrt(.4) for k in (1, 2) for f in (np.cos, np.sin)]])
    if name in ("visual", "last", "mean", "ema", "three", "both", "fifo"):
        v = 2.**np.arange(5)
        return dict(visual=q[:0], last=np.eye(5)[-1:], mean=q[:1], ema=v[None]/np.linalg.norm(v),
                    three=np.eye(5)[-3:], both=q, fifo=np.eye(5))[name]
    if name in ("swap", "swap_at_read"):
        return q[:3, [0, 2, 1, 3, 4]]
    if name == "mute":
        return q[:3]*np.array([[1.], [0.], [0.]])
    return q[:3]


def regression(x: np.ndarray, target: np.ndarray, diag: np.ndarray) -> np.ndarray:
    """Solve unnormalized ridge; exact zero columns carry zero coefficients."""
    v = np.zeros((x.shape[1], target.shape[1]))
    keep = diag > 0
    k = x[:, keep]
    v[keep] = np.linalg.solve(k.T@k+.01*np.diag(diag[keep]), k.T@target)
    return v


def fit(history: list, name: str) -> np.ndarray:
    """Fit on concatenated historical rows rather than incremental normal equations."""
    evidence = history[::2] if name == "imagined" else history
    x, prior, final, command = (np.concatenate([a[j] for a in evidence]) for j in range(4))
    h = -prior if name.startswith("prior_") else final-prior
    use_visual = name not in ("history", "prior_only")
    d = x.shape[1] if use_visual else 0
    q = basis(name)
    z = np.column_stack((x[:, :d], (q@h).reshape(len(x), -1)))
    r = np.r_[np.sum(x[:, :d]**2, 0), np.full(2*len(q), (h**2).sum()/10.)]
    beta = regression(z, command, r)
    return beta if use_visual else np.vstack((np.zeros((x.shape[1], 2)), beta))


def solve(coef, name, x, prior, final, command):
    """Reconstruct the two-axis implicit revision by finite changes along unit shifts."""
    def readout(h):
        v = np.column_stack((x, (basis(name)@h).reshape(len(x), -1)))
        return v@coef
    delta = -prior if name.startswith("prior_") else final-prior
    gap = readout(delta)-command
    unit = np.eye(2)
    response = np.zeros((2, 2))
    if not name.startswith("prior_"):
        for i in range(2):
            response[i] = (readout(delta+unit[i])-command-gap).mean(0)
    jac = 15*unit-response
    a, s, b = np.linalg.svd(jac)
    req = 15*((gap@b.T)/s)@a.T if s.min() >= 3.75 else np.zeros_like(gap)
    return req, gap, s


def audit_batch(row: dict, key: str, meta: dict, archive, history: list, previous: dict) -> dict:
    data = run.history.source(key, meta)
    ids, commands = run.history.old.before(key, data, meta)
    cached = run.load(key, row["arrays"])
    check(np.array_equal(cached["slots"], ids), "Wrong replan index")
    limit = float(np.sqrt(np.mean(np.square(meta["scaler"][1]))))
    source = read(run.frames.DEV/run.frames.PANELS[meta["panel"]][0]/f"{key}-identity.json")
    prefix = np.zeros((100, 5, 2), dtype=np.float32)
    for i, (e, t) in enumerate(source["starts"]):
        j = int(archive["ep_offset"][e])+t
        if t:
            a = archive["action"][max(j-5, j-t):j]
            prefix[i, -len(a):] = np.nan_to_num(a)
    check(row["prefix"] == digest(prefix) == source["trace"]["initial_history_sha256"], "Changed initial history")
    z = data["start"].astype(float)
    u, plan = commands[:100].astype(float), commands[100:].astype(float)
    start = prefix.astype(float)
    actual = (z[100:]-z[ids], start[ids], u[ids, -5:], u[ids].sum(1))
    second = (data["goal"][100:]-z[100:], u[ids, -5:], plan[:, -5:], plan.sum(1))
    active = previous["active"]
    gate = row["gate"]
    check(gate["before"] == active and gate["measured"] == len(ids), "Changed admission timing")
    errors, audit, controls = {}, {}, {}

    def validate(name, left, right, threshold=1.e-9):
        value = float(np.max(np.abs(np.asarray(left)-np.asarray(right))))
        check(value < threshold, f"Mismatch {key} {name}: {value}")
        errors[name] = max(errors.get(name, 0.), value)

    cache = {}
    for i, name in enumerate(ARMS):
        expected = plan.copy()
        if not history or name == "frozen":
            validate("cold", cached["physical"][i], expected)
            check(all(not np.any(cached[m][i]) for m in ("request", "gap", "singular")), "Cold intervention")
            continue
        mode = {"swap_at_read": "harmonic", "mute": "harmonic", "first": "harmonic",
                "dynamic": "both" if active else "harmonic"}.get(name, name)
        if mode not in cache:
            cache[mode] = fit(history, mode)
        coef = previous["first"] if name == "first" else cache[mode]
        validate("head", coef, cached["coef_"+name])
        use = mode if name == "dynamic" else name
        req, gap, s = solve(coef, use, *second)
        for field, ref in zip(("request", "gap", "singular"), (req, gap, s)):
            validate(field, cached[field][i], ref)
        norm = np.linalg.norm(req, axis=1, keepdims=True)
        expected[:, 10:] += (req/np.maximum(15., norm/limit))[:, None]
        validate("action", cached["physical"][i], expected, 1.e-6)
        r, g, singular = solve(coef, use, *actual)
        scores = dict(reconstruction=float((g*g).sum()), correction=float((r*r).sum()), minimum=float(singular[-1]))
        for m in scores:
            validate("score", scores[m], gate["checks"][name][m], 1.e-8)
        audit[name] = dict(**scores, fallback=int(s[-1] < 3.75)*len(ids), clipped=int((norm > 15*limit).sum()))
    if history:
        for n in ("prior_visual", "prior_only"):
            _, g, _ = solve(fit(history, n), n, *actual)
            controls[n] = float((g*g).sum())
        first = u[ids, :20].sum(1)
        final = u[ids, -5:].sum(1)
        controls["only_last_five"] = controls["first_energy"] = float((first**2).sum())
        controls["last_energy"] = float((final**2).sum())
        _, h, f, total = (np.concatenate([a[k] for a in history[1::2]]) for k in range(4))
        q = (basis("harmonic")@h).reshape(len(h), -1)
        out = np.column_stack((total-f.sum(1), f.sum(1)))
        readout = regression(q, out, np.full(q.shape[1], (h*h).sum()/10))
        pred = (basis("harmonic")@actual[1]).reshape(len(ids), -1)@readout
        controls["predict_first"] = float(((pred[:, :2]-first)**2).sum())
        controls["predict_last"] = float(((pred[:, 2:]-final)**2).sum())
        a, b = (audit[m]["reconstruction"] for m in ("harmonic", "both"))
        previous["a"] += a
        previous["b"] += b
        previous["wins"] = previous["wins"]+1 if b < a else 0
        if previous["wins"] >= 2 and previous["b"] <= .99*previous["a"]:
            previous["active"] = True
        for name, k in (("old", "a"), ("new", "b")):
            validate("admission", previous[k], gate["gate"][name], 1.e-8)
        check(gate["gate"]["consecutive"] == previous["wins"], "Inconsistent winning streak")
        check(np.array_equal(cached["physical"][ARMS.index("dynamic")],
                             cached["physical"][ARMS.index("both" if active else "harmonic")]), "Wrong activation")
    check(gate["after"] == previous["active"] and gate["gate"]["batches"] == len(history)//2, "Stale admission")
    x = np.diff(np.concatenate([z[:100, None], data["path"][:100]], 1), axis=1)
    blocks = u.reshape(100, 5, 5, 2)
    h = np.concatenate((start[:, None], blocks[:, :-1]), 1)
    history.extend([(x.reshape(500, -1), h.reshape(500, 5, 2), blocks.reshape(500, 5, 2),
                     blocks.sum(2).reshape(-1, 2)), actual])
    if previous["first"] is None:
        previous["first"] = fit(history, "harmonic")
    for name, fitted in row["after"].items():
        rows = history[::2] if name == "imagined" else history
        check(fitted["n"] == sum(len(q[0]) for q in rows), "Bad update count")
        validate("norm", fitted["energy"], sum(((q[2]-q[1])**2).sum()/10. for q in rows))
    return dict(active=active, after=gate["after"], warm=len(history) > 2, group=row["panel"], draw=row["draw"],
                weight=row["weight"], n=len(ids), checks=audit, controls=controls, errors=errors,
                energy=float((actual[-1]**2).sum()))


def audit() -> dict:
    import h5py
    import hdf5plugin  # noqa: F401

    receipt = read(run.OUTPUT)
    check(receipt["code"] == run.versions() and receipt["arms"] == list(ARMS), "Changed fit")
    data, _ = run.history.old.regression.prior.inputs()
    result = {}
    with h5py.File(run.enc.HOME/"datasets/pusht_expert_train.h5", "r") as f:
        for group, weight, keys in run.history.batches(data):
            history = []
            previous = dict(first=None, active=False, a=0., b=0., wins=0)
            last = None
            for j, key in enumerate(keys):
                row = receipt["panels"][key]
                check((group, weight, j, data[key]["draw"]) == (row["panel"], row["weight"], row["batch"], row["draw"])
                      and (last is None or last == row["before"]), "Input order or learner mutation")
                result[key] = audit_batch(row, key, data[key], f, history, previous)
                last = row["after"]
    check(len(result) == len(receipt["panels"]) == 36, "Incomplete temporal inverse states")
    return result


def evaluate(workers: int, verify: bool) -> None:
    checked = audit()
    print("Reproduced all projected temporal inputs", len(checked), flush=True)
    earliest = {m: 51 if m == "frozen" else 36 for m in ARMS}
    results = late.replay(run, earliest, ("frozen", "visual", "harmonic", "fifo", "three", "mean"), workers)
    active = {}
    for group in ("validation", "replication"):
        selected = {(v["weight"], v["draw"]) for v in checked.values() if v["group"] == group and v["active"]}
        rows = [r for r in results["rows"] if r["panel"] == group and (r["weight"], r["draw"]) in selected]
        changed, rescued, harmed = 0, 0, 0
        for row in rows:
            if row["steps"] <= 25:
                continue
            a, b = (row["results"][m] for m in ("dynamic", "harmonic"))
            changed += int(a["executed"] != b["executed"])
            rescued += int(a["success"] and not b["success"])
            harmed += int(b["success"] and not a["success"])
        active[group] = dict(n=len(rows), changed=changed, rescued=rescued, harmed=harmed)
    results.update(checks=checked, active=active, code=run.e1.sha256_file(Path(__file__)),
                   parent=run.e1.sha256_file(run.OUTPUT), addendum=run.e1.sha256_file(ADDENDUM))
    run.frames.save(OUTPUT, results, verify)
    print("Verified boundary memory", len(results["rows"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    evaluate(args.workers, args.verify)
