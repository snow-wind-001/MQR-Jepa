"""Independent filter fitting, old-version attribution and replay under two-frame feedback."""
from __future__ import annotations

from math import comb
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_actuator_growth as old
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_endpoint_bank as run

METHODS, BANKS = run.METHODS, run.bank.BANKS
ORIGIN = dict(version=0, depth=0, pole=0., real=1., imag=0.)


def signal(u: np.ndarray, d: int, r: float) -> np.ndarray:
    """Explicit impulse convolution for a cascade of lagged, normalized low-pass filters."""
    if d == 0:
        return u.astype(float)
    t = u.shape[1]
    kernel = np.array([0. if k < d else comb(k-1, d-1) * r**(k-d) * (1.-r)**d for k in range(t)])
    index = np.arange(t)[:, None] - np.arange(t)[None, :]
    return np.where(index >= 0, kernel[index], 0.) @ u


def matrix(s: dict) -> np.ndarray:
    return np.array([[s["real"], s["imag"]], [-s["imag"], s["real"]]])


def delayed(u: np.ndarray, s: dict) -> np.ndarray:
    return signal(u, s["depth"], s["pole"]) @ matrix(s)


def huber(residual: np.ndarray) -> np.ndarray:
    t = np.sqrt(np.square(residual).sum(-1))
    return .5*np.minimum(1., t)**2 + np.maximum(0., t-1.)


def design(x: np.ndarray) -> np.ndarray:
    return np.stack([x, np.column_stack((-x[:, 1], x[:, 0]))], axis=2)


def fitted(u: np.ndarray, y: np.ndarray, d: int, r: float, version: int) -> tuple:
    z = design(signal(u, d, r).sum(1))
    weight = np.ones((len(y), 1))
    for _ in range(6):
        rows = np.vstack(((z*weight[:, :, None]).reshape(-1, 2), np.eye(2)))
        labels = np.r_[(y*weight).reshape(-1), 1., 0.]
        ab = np.linalg.lstsq(rows, labels, rcond=None)[0]
        residual = z @ ab - y
        weight = 1. / np.sqrt(np.maximum(1., np.linalg.norm(residual, axis=1, keepdims=True)))
    cost = huber(residual).sum() + .5*np.square(ab - [1., 0.]).sum()
    return float(cost), dict(version=version, depth=d, pole=r, real=float(ab[0]), imag=float(ab[1]))


def adjust(s: dict, u: np.ndarray, y: np.ndarray) -> dict:
    z = design(signal(u[None], s["depth"], s["pole"]).sum(1))[0]
    prior = np.array([s["real"], s["imag"]])
    if np.linalg.norm(z @ prior - y) <= 1.:
        return s
    g = np.linalg.lstsq(np.vstack((z, 3.*np.eye(2))), np.r_[y, 3.*prior], rcond=None)[0]
    return {**s, "version": max(1, s["version"]), "real": float(g[0]), "imag": float(g[1])}


def discrepancy(actual: dict, expected: dict) -> float:
    check(all(actual[k] == expected[k] for k in ("version", "depth", "pole")), "Changed slot")
    error = float(abs(matrix(actual) - matrix(expected)).max())
    check(error < 1.e-9, "Changed learned gain")
    return error


class Replay:
    """Independently reconstruct one bank from the old batches alone."""

    def __init__(self, name: str):
        self.name = name
        self.book = {0: ORIGIN}
        self.current = 0
        self.age = {0: 0}
        self.cap = {"open": 4, "first": 1}.get(name, 0)
        self.new = []
        self.shadows = {}

    def route(self, u: np.ndarray, y: np.ndarray, recent: bool = False) -> dict:
        if not len(u):
            return self.book[self.current]

        def key(s):
            loss = float(huber(delayed(u, s).sum(1) - y).mean())
            return loss, s["depth"], s["version"], s["pole"]

        def wins(a, b):
            return key(a)[0] < min(.9*key(b)[0], key(b)[0] - .02)

        others = [s for i, s in self.book.items() if i in (0, self.current)
                  or not (self.name == "recent" or recent)]
        best = min(others, key=key)
        for item in sorted(self.new, key=key):
            if not wins(item, best):
                continue
            if item["depth"] > self.cap:
                low = [m for m in self.new if m["depth"] < item["depth"]]
                if not wins(item, min(low, key=key)):
                    continue
            return item
        return best if wins(best, self.book[self.current]) else self.book[self.current]

    def learn(self, u: np.ndarray, y: np.ndarray, turn: int, record: dict, cached: dict) -> float:
        chosen = self.route(u, y)
        peak = discrepancy(record["active"], chosen)
        if len(u):
            j = chosen["version"]
            if j not in self.book and len(self.book) == 9:
                victim = min(set(self.book) - {self.current, 0}, key=lambda v: (self.age[v], v))
                del self.book[victim], self.age[victim]
            self.current = j
            self.book[j], self.age[j] = chosen, turn
            self.cap = max(chosen["depth"], self.cap)
        mx = {"open": 4, "first": 1, "static": 0}.get(self.name, min(4, self.cap+1))
        count = min(mx+1, 1) if len(y) < 2 else mx+1
        count = count if len(u) else 0
        check(len(record["pending"]) == count and record["highest"] == self.cap
              and record["stored"] == sorted(self.book), "Noncausal growth")
        self.new = []
        candidates = []
        for d, supplied in enumerate(record["pending"]):
            poles = [0.] if d == 0 or self.name == "delay" else [0., .25, .5, .75, .875]
            values = []
            for r in poles:
                loc = (self.name == "pixels", d, r)
                if loc not in cached:
                    cached[loc] = fitted(u, y, d, r, turn)
                values.append(cached[loc])
            cost, model = min(values, key=lambda q: (q[0], q[1]["pole"]))
            peak = max(peak, discrepancy(supplied["model"], model), abs(supplied["fit"] - cost))
            self.new.append(model)
            candidates.append((cost, model))
        self.shadows[turn] = candidates
        check(peak < 1.e-9, "Incorrect prior fit")
        return peak


def observations(chart, x: dict, logged: dict) -> tuple:
    past = x["first_request"][x["active"]].astype(float).clip(-1., 1.)
    nominal = x["second_request"].copy()
    live = x["active"]
    q = []
    for j, i in enumerate(live):
        pair = torch.as_tensor(np.stack((x["first_current"][i], x["second_current"][j])), device="cuda:0")
        z = chart(pair).cpu().numpy() * 20.
        q.append(np.diff(z.astype(float), axis=0)[0])
    q = np.array(q).reshape(-1, 2)
    pixels = np.array([x["pixels"][4 + sum(x["stop"][:i+1]) - 1] - x["pixels"][i]
                       for i in live]).reshape(-1, 2) / 5.
    check(np.array_equal(q, logged["q"]) and np.allclose(pixels, logged["pixels"], atol=1.e-10, rtol=0.),
          "Wrong paired image observation")
    return past, nominal, dict(q=q, pixels=pixels)


def independent(state: dict, u: np.ndarray, y: dict) -> dict:
    """Single-row reconstruction. No other episode in this batch may affect the choice."""
    a = u[None]
    forecast = {k: s.route(a, y["pixels" if k == "pixels" else "q"][None]) for k, s in state.items()}
    bank, main = state["grow"], forecast["grow"]
    lower = main
    if main["depth"]:
        eligible = [p for p in bank.shadows[main["version"]] if p[1]["depth"] < main["depth"]]
        lower = min(eligible, key=lambda q: (q[0], q[1]["depth"]))[1]
    return dict(original=ORIGIN, **forecast, isolated=adjust(ORIGIN, u, y["q"]),
                refit=adjust(main, u, y["q"]), cold=main, lower=lower,
                no_recall=bank.route(a, y["q"][None], True), active=bank.book[bank.current])


def slot(s: dict) -> dict:
    """Recover the polynomial port weights from the first d+1 independent impulse samples."""
    size = 1 + s["depth"]
    impulse = np.zeros((2, size, 2))
    impulse[:, 0] = np.eye(2)
    rows = old.jordan(impulse, s["pole"], s["depth"]).reshape(2*size, 2*size)
    target = delayed(impulse, s).reshape(2*size, 2)
    return dict(version=s["version"], pole=s["pole"], beta=np.linalg.solve(rows, target).tolist())


def verify_decisions(state: dict, u: np.ndarray, v: np.ndarray, y: dict, request: dict, log: dict) -> dict:
    gaps = dict(parameters=0., inverse=0., forecast=0.)
    check(set(request["selection"]) == set(METHODS) and log["plans"].shape == (len(METHODS), len(u), 25, 2)
          and log["predicted"].shape == log["plans"].shape, "Changed method panel")
    for i, (a, b) in enumerate(zip(u, v, strict=True)):
        actual = independent(state, a, {k: t[i] for k, t in y.items()})
        memo = {}
        for j, name in enumerate(METHODS):
            rec = request["selection"][name][i]
            s = actual[name]
            gaps["parameters"] = max(gaps["parameters"], discrepancy(rec, s))
            before = a if name != "cold" else np.zeros_like(a)
            key = (tuple(sorted(s.items())), name == "cold")
            if key not in memo:
                full = np.concatenate((before, b.astype(float).clip(-1., 1.)))
                predict = delayed(full[None], s)[0, 25:]
                plan = old.inverse(slot(s), before, b)
                memo[key] = predict, plan
            p, t = memo[key]
            gaps["forecast"] = max(gaps["forecast"], float(abs(log["predicted"][j, i] - p).max()))
            gaps["inverse"] = max(gaps["inverse"], float(abs(log["plans"][j, i] - t).max()))
    check(gaps["parameters"] < 1.e-9 and gaps["inverse"] < 2.e-6 and gaps["forecast"] < 1.e-9,
          "Bad actuator implementation")
    return gaps


def common_motion(x: dict, trace: dict, predicted: np.ndarray) -> dict:
    """Common original second trajectory; score only transitions executed before its own stop."""
    active = x["active"]
    hit = trace["hit"][0, active]
    n = np.where(hit, hit - 25, 25)
    motors = trace["motor"][0, active].astype(float)
    positions = trace["positions"][0, active].astype(float)
    start = x["start_position"][:, None]
    move = np.diff(np.concatenate((start, positions), 1), axis=1) / 5.
    out = {}
    for j, name in enumerate(METHODS):
        m = {}
        for k, target in (("transmission", motors), ("movement", move)):
            losses = {}
            for h in (1, 3, 5):
                err = old.errors(predicted[j] - target, n, h)
                losses[str(h)] = [len(err), float(np.sum(err ** 2))]
            m[k] = losses
        out[name] = m
    return out


def controls(x: dict, trace: dict, req: dict, state: Replay) -> dict:
    contrasts = {}
    for k, name in enumerate(METHODS):
        for other in ("original", "grow"):
            if other == name:
                continue
            j = METHODS.index(other)
            asked, applied, _ = old.compare_actions(x, trace, k, j)
            success = trace["hit"][k] > 0
            reference = trace["hit"][j] > 0
            saved, lost = success & ~reference, reference & ~success
            check(((saved | lost) <= applied).all(), "An outcome changed without different motors")
            contrasts[name + "-" + other] = dict(requested=asked.tolist(), changed=applied.tolist(),
                                                 saved=saved.tolist(), lost=lost.tolist())
    choices = []
    for i, s in zip(x["active"], req["selection"]["grow"], strict=True):
        choices.append(dict(slot=int(i), **s, retained=s["version"] in state.book,
                            dormant=s["version"] in state.book and s["version"] not in (0, state.current)))
    return dict(choices=choices, active=state.current, contrasts=contrasts,
                hits={k: trace["hit"][j].tolist() for j, k in enumerate(METHODS)})


def total(rows: list) -> dict:
    result = {}
    for key in METHODS:
        count = sum(sum(t > 0 for t in r["hits"][key]) for r in rows)
        values = {}
        for kind in ("transmission", "movement"):
            m = {}
            for h in ("1", "3", "5"):
                n, s = np.sum([r["forecast"][key][kind][h] for r in rows], axis=0)
                m[h] = dict(n=int(n), error=float(s/n) if n else None)
            values[kind] = m
        result[key] = dict(success=count, **values)
    effects = {k: {m: int(sum(sum(r["contrasts"][k][m]) for r in rows))
                   for m in ("saved", "lost", "changed", "requested")} for k in rows[0]["contrasts"]}
    return dict(n=len(rows)*4, methods=result, effects=effects)


def recalls(rows: list) -> dict:
    """Count the same surviving parameter vector, not a new filter of matching depth."""
    events, verified = [], []
    for i, a in enumerate(rows):
        for v in a["choices"]:
            if not v["dormant"] or v["depth"] == 0:
                continue
            def same(t):
                return all(t[k] == v[k] for k in ("version", "depth", "pole", "real", "imag"))
            previous = [j for j in range(i) if any(same(t) for t in rows[j]["choices"])]
            changed = [j for j in previous if any(same(t) and rows[j]["contrasts"]["grow-original"]["changed"][t["slot"]]
                                                for t in rows[j]["choices"])]
            gap = bool(previous) and any(r["condition"] != a["condition"]
                                         for r in rows[previous[-1]+1:i])
            eff = a["contrasts"]["no_recall-grow"]
            idx = v["slot"]
            valid = bool(changed and rows[changed[0]]["condition"] == a["condition"] and gap and eff["changed"][idx])
            e = dict(batch=a["batch"], slot=idx, version=v["version"], depth=v["depth"], valid=valid,
                     changed=eff["changed"][idx], saved=eff["lost"][idx], lost=eff["saved"][idx])
            events.append(e)
            if valid:
                verified.append(e)
    return dict(events=events, verified=len(verified), batches=len({v["batch"] for v in verified}),
                versions=len({v["version"] for v in verified}), saved=sum(v["saved"] for v in verified),
                lost=sum(v["lost"] for v in verified))


def complete(rows: list) -> dict:
    segments = [rows[i:i+32] for i in range(0, len(rows), 32)]
    streams = [total(part) for part in segments]
    summary = total(rows)
    checks = {}
    for k in summary["effects"]:
        deltas = [v["effects"][k]["saved"] - v["effects"][k]["lost"] for v in streams]
        checks[k] = dict(deltas=deltas, p=old.signflip(deltas))
    used = [t for r in rows for t in r["choices"]]
    return dict(all=summary, streams=streams, tests=checks, reuse=[recalls(t) for t in segments],
                selected=[sum(t["depth"] == d for t in used) for d in range(5)],
                introduced=[sum(r["growth"] == d for r in rows) for d in range(1, 5)],
                provisional=sum(not t["retained"] for t in used), dormant=sum(t["dormant"] for t in used),
                by_condition={k: total([t for t in rows if t["condition"] == k])
                              for k in sorted({t["condition"] for t in rows})},
                peak={k: max(t["gaps"][k] for t in rows) for k in rows[0]["gaps"]})


@torch.no_grad()
def main() -> None:
    a, gpu = run.source.options(), run.source.data.setup()
    cfg, env_cfg, src = run.parent(a.pilot, gpu)
    root, cache = run.paths(a.pilot)
    report = signed(root / "submitted.json")
    check(cfg == read(root / "design.json") and report["design"] == sha(root / "design.json")
          and len(report["batches"]) == cfg["batches"], "Unsubmitted or changed protocol")
    chart = run.source.fit.restore("chart", 0)
    rows = []
    with h5py.File(run.source.data.DB, "r", swmr=True) as f, run.source.native.simulator("tworoom") as env:
        old.camera.schedule(env_cfg, f)
        for b, label in enumerate(env_cfg["channels"]):
            tag = f"{b:03d}"
            if b % 32 == 0:
                state = {k: Replay(k) for k in BANKS}
            file, trial = root / "batches" / (tag + ".json"), root / "forecasts" / (tag + ".json")
            data, control = signed(file), signed(trial)
            check(sha(file) == report["batches"][tag] and sha(trial) == data["request"]
                  and data["batch"] == control["batch"] == b and data["design"] == control["design"] == report["design"]
                  and data["parent"] == src[2]["batches"][tag], "Changed endpoint sequence")
            _, x = old.camera.get(*src, b)
            arrays = run.archive.retrieve(cache / (tag + "-plans.npz"), control["arrays"])
            u, v, y = observations(chart, x, arrays)
            check(digest(u) == control["command"] and digest(v) == control["nominal"], "Different requests")
            gaps = verify_decisions(state, u, v, y, control, arrays)
            trace = run.archive.retrieve(cache / (tag + ".npz"), data["trace"])
            trace["plans"] = arrays["plans"]
            origins = env_cfg["origins"][4*b:4*b+4]
            prefix = old.replay(env, f, origins, b, label, x, trace)
            first = np.array([f["proprio"][int(f["ep_offset"][e])+t] for e, t in origins], dtype=float)
            start = (first + 5.*prefix.sum(1))[x["active"]]
            detail = controls(x, trace, control, state["grow"])
            scores = common_motion(dict(x, start_position=start), trace, arrays["predicted"])
            cap = state["grow"].cap
            memo = {}
            for key, routing in state.items():
                error = routing.learn(u, y["pixels" if key == "pixels" else "q"], b%32+1, data["update"][key], memo)
                gaps["fit"] = max(gaps.get("fit", 0.), error)
            height = state["grow"].cap
            rows.append(dict(condition=label, batch=b, gaps=gaps, growth=height if height > cap else 0,
                             forecast=scores, **detail))
            if (b+1)%8 == 0 or a.pilot:
                print("Rebuilt endpoint decisions", tag, flush=True)
    run.seal(root / "rows.json", dict(submitted=sha(root / "submitted.json"), batches=rows), a.verify)
    run.seal(root / "audit.json", dict(submitted=sha(root / "submitted.json"), rows=sha(root / "rows.json"),
                                      **complete(rows)), a.verify)


if __name__ == "__main__":
    main()
