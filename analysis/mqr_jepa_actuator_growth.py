"""Independently reconstruct the actuator study with ordinary Jordan coordinates."""
from __future__ import annotations

from itertools import product
from math import comb
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from analysis import mqr_jepa_actuator_stream as camera
from analysis.mqr_jepa_room_excitation import columns
from experiments import mqr_jepa_actuator_growth as run

METHODS, ARMS = run.METHODS, run.ARMS
POLES = (0., .25, .5, .75, .9)
SPANS = (1, 3, 5)


def depth(s: dict) -> int:
    return len(s["beta"])//2-1


def jordan(x: np.ndarray, pole: float, order: int) -> np.ndarray:
    """Ordinary repeated-root system with a triangular change of basis to lattice features."""
    if x.ndim != 3 or x.shape[-1] != 2 or order not in range(5) or not 0. <= pole < 1.:
        raise ValueError("Two-dimensional stable command history required")
    if not order:
        return x.astype(float)
    s = np.sqrt(1.-pole*pole)
    transform = np.zeros((order, order))
    for j in range(order):
        for k in range(j+1):
            transform[j, k] = s*comb(j,k)*pole**(j-k)*(-s*s)**k
    q = np.zeros((len(x), x.shape[1]+1, order, 2))
    for t in range(x.shape[1]):
        q[:, t+1] = q[:, t]*pole
        q[:, t+1, 0] += x[:, t]
        q[:, t+1, 1:] += q[:, t, :-1]
    h = (transform @ q[:, :-1]).reshape(*x.shape[:2], 2*order)
    return np.concatenate((x, h), axis=2)


def response(s: dict, u: np.ndarray) -> np.ndarray:
    return jordan(u, s["pole"], depth(s)) @ np.array(s["beta"])


def exposure(x: dict, key: str) -> np.ndarray:
    """Unpack observed position sequences by episode, not by a constant segment size."""
    p = x[key].astype(float)/(5. if key == "pixels" else 1.)
    labels = np.zeros((4, 25, 2))
    for i, a in enumerate(np.split(p[4:], np.cumsum(x["stop"])[:-1])):
        labels[i, :len(a)] = a - np.concatenate((p[i:i+1], a[:-1]))
    return labels


def errors(dy: np.ndarray, n: np.ndarray, span: int) -> np.ndarray:
    """Sum over contiguous, uncensored windows only. Returns [examples,2]."""
    rows = [np.lib.stride_tricks.sliding_window_view(z[:stop], span, axis=0).sum(-1)
            for z,stop in zip(dy, n, strict=True) if stop >= span]
    return np.concatenate(rows) if rows else np.empty((0, 2))


def robust(e: np.ndarray) -> np.ndarray:
    r = np.sqrt((e*e).sum(-1))
    return .5*np.minimum(r, .2)**2+.2*np.maximum(0., r-.2)


def prefix_loss(s: dict, u: np.ndarray, y: np.ndarray, n: np.ndarray) -> np.ndarray:
    e = response(s, u[:, :12])-y[:, :12]
    return np.array([robust(errors(e, np.minimum(n, 12), h)/np.sqrt(h)).mean() for h in SPANS])


def refit(u: np.ndarray, y: np.ndarray, n: np.ndarray, order: int, poles: tuple) -> tuple:
    """Use augmented least squares, including the nominal prior, independently of CUDA."""
    valid = np.arange(25)[None] < n[:, None]
    target = y[valid]
    width = 2+2*order
    prior = np.eye(width, 2)
    candidates = []
    for pole in poles if order else (0.,):
        a = jordan(u, pole, order)[valid]
        scale = np.ones((len(a), 1))
        for _ in range(6):
            z = np.vstack((a*scale, np.sqrt(.1)*np.eye(width)))
            b = np.vstack((target*scale, np.sqrt(.1)*prior))
            beta = np.linalg.lstsq(z, b, rcond=None)[0]
            residual = a@beta-target
            scale = np.sqrt(.2/np.maximum(.2, np.linalg.norm(residual, axis=1, keepdims=True)))
        penalty = robust(residual).sum()+.05*np.sum((beta-prior)**2)
        candidates.append((penalty, pole, beta))
    return min(candidates, key=lambda a:a[:2])[1:]


def check_train(r: dict, name: str, u: np.ndarray, y: np.ndarray, n: np.ndarray, cache: dict) -> float:
    gap = 0.
    poles = (0.,) if name in ("fifo", "fifo4") else POLES
    for s in r["versions"]:
        key = name=="pixels", depth(s), poles
        if key not in cache:
            cache[key] = refit(u, y, n, depth(s), poles)
        pole, beta = cache[key]
        gap = max(gap, float(abs(s["beta"]-beta).max()))
        check(pole == s["pole"] and gap <= 1.e-9, "Posterior or selected pole changed")
    return gap


def choose(pool: list, earlier: list, current: dict, scores: dict, staged: bool, hi: int) -> dict:
    def rank(v):
        return float(scores[id(v)].mean()), depth(v), v["version"], v["pole"]

    def better(a,b):
        x, y = rank(a)[0], rank(b)[0]
        return x < min(y-.001, .90*y)

    benchmark = min(pool, key=rank)
    old = benchmark
    if not better(old, current):
        old = current
    admitted = []
    for new in earlier:
        if not better(new, benchmark):
            continue
        if staged and depth(new) > hi:
            lower = min((v for v in earlier if depth(v)<depth(new)), key=rank)
            if not better(new, lower) or np.any(scores[id(new)]>=scores[id(lower)]):
                continue
        admitted.append(new)
    return min(admitted, key=rank) if admitted else old


class CheckBank:
    """External history and replay of the acceptance and eviction rules."""

    def __init__(self, name: str):
        self.name = name
        self.active = self.highest = 0
        self.live = {0:dict(version=0, pole=0., beta=np.eye(2).tolist())}
        self.choices = []
        self.history = {}

    def inspect(self, index: int, route: dict, selected: dict, fitted: dict,
                u: np.ndarray, y: np.ndarray, n: np.ndarray) -> None:
        name = self.name
        old = self.active
        current = self.live[old]
        pending = self.history.get(index, [])
        small = [s for k,s in self.live.items() if k in (0,old)]
        pool = list(self.live.values()) if name != "recent" else small
        needed = pool+pending
        check(route["before"] == self.highest and route["old"] == old
              and route["available"] == [depth(s) for s in pending], "Premature order")
        if n.max() < 5:
            check(not route["panel"], "Censored evidence")
            s = limited = current
        else:
            scores = {id(v):prefix_loss(v, u, y, n) for v in needed}
            check(len(route["panel"]) == len(needed), "Unexpected selection candidates")
            for row, v in zip(route["panel"], needed, strict=True):
                check(row[:3] == [v["version"], depth(v), v["pole"]]
                      and np.allclose(row[3], scores[id(v)], rtol=0, atol=1.e-11), "Validation mismatch")
            staged = name in ("grow", "pixels", "fifo", "recent")
            args = pending, current, scores, staged, self.highest
            s = choose(pool, *args)
            limited = choose(small, *args)
        check(selected[name] == s, "Unexpected routing choice")
        if name == "grow":
            less = s
            if depth(s) and n.max() >= 5:
                models = [v for v in self.history[s["version"]] if depth(v)<depth(s)]
                less = min(models, key=lambda v:(prefix_loss(v, u, y, n).mean(), depth(v)))
            erased = dict(s, beta=s["beta"][:-2]) if depth(s) else s
            check(selected["drop"] == erased and selected["lower"] == less and selected["clear"] == s
                  and selected["no_recall"] == limited and selected["original"] == self.live[0],
                  "Invalid ablation")
        now = s["version"]
        check(route["dormant"] == (now in self.live and now not in (0,old))
              and route["grew"] == (depth(s)>self.highest), "Wrong growth event")
        if now not in self.live and len(self.live) == 9:
            removal = next(k for k in reversed(list(dict.fromkeys(reversed(self.choices))))
                           if k not in (0,old) and k in self.live)
            del self.live[removal]
        self.live[now] = s
        self.active = now
        self.choices.append(now)
        self.highest = max(self.highest, depth(s))
        check(route["slots"] == sorted(self.live) and route["highest"] == self.highest, "Storage changed")
        fit = fitted["versions"]
        expected = dict(static=[0], one=[1], four=[4], fifo4=[4], all=list(range(5)))
        check([depth(v) for v in fit] == expected.get(name, list(range(min(self.highest+2, 5))))
              and all(v["version"] == index+1 for v in fit), "Unfitted version or order")
        sizes = sum(32*(1+depth(r))+24 for r in self.live.values())+24
        count = sum(1 if depth(r)==0 or name in ("fifo","fifo4") else 5 for r in fit)
        check(fitted["bytes"] == sizes+sum(32*(1+depth(r))+16 for r in fit)
              and fitted["fits"] == count and fitted["solves"] == 6*count
              and fitted["active_state_bytes"] == 64*depth(s), "Incorrect costs")
        self.history[index+1] = fit


def inverse(s: dict, past: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Recompute the inverse with a stacked design matrix and an explicitly shifted impulse."""
    if not s["version"]:
        return v.copy()
    wish = v.astype(float).clip(-1., 1.).ravel()
    z = np.zeros((2, 25, 2))
    z[:, 0] = np.eye(2)
    taps = response(s, z)
    H = np.zeros((50,50))
    for j in range(25):
        H[2*j:, 2*j:2*j+2] = taps[:, :25-j].reshape(2,-1).T
    before = np.concatenate((past.astype(float).clip(-1.,1.), np.zeros((25,2))))
    off = response(s, before[None])[0, 25:].ravel()
    C = np.kron(np.tril(np.ones((25,25))), np.eye(2))
    A = np.vstack((H, .5*C@H, np.sqrt(.08)*np.eye(50)))
    b = np.r_[wish-off, .5*C@(wish-off), np.sqrt(.08)*wish]
    step = np.linalg.norm(A, ord=2)**-2
    x, look, weight = wish, wish, 1.
    for _ in range(80):
        x_new = np.maximum(-1., np.minimum(1., look-step*(A.T@(A@look-b))))
        nxt = .5+np.hypot(weight, .5)
        look = x_new+(weight-1.)*(x_new-x)/nxt
        x, weight = x_new, nxt
    return x.reshape(25,2)


def excitation(request: np.ndarray, n: np.ndarray, horizon: int, step: int) -> dict:
    """Only full executed intervals of each episode count, grouped exactly as routed."""
    check(n.shape == (4,) and horizon in (12,25) and step in (1,5), "Wrong excitation design")
    x = columns(request, step)
    valid = np.arange(1, 1+25//step)*step <= np.minimum(n, horizon)[:, None]
    a = x[valid]
    s = np.linalg.svd(a, compute_uv=False)
    rank = int(np.linalg.matrix_rank(a)) if len(a) else 0
    return dict(rows=len(a), rank=rank, minimum=float(s[-1]) if len(s)==10 else 0.,
                condition=float(s[0]/s[-1]) if rank==10 else None)


def replay(env, f, origins: list, b: int, label: str, x: dict, trace: dict) -> np.ndarray:
    """Check all unique transmitted sequences, retaining no outcomes beyond first success."""
    targets = np.zeros((4, 25, 2))
    n = len(METHODS)
    hit = np.zeros((n,4), np.int64)
    motors = np.zeros((n,4,25,2), np.float32)
    positions = np.zeros_like(motors)
    for i,(episode, start) in enumerate(origins):
        ix = int(f["ep_offset"][episode])+start
        init, goal = f["proprio"][ix], f["proprio"][ix+25]
        rows = np.flatnonzero(i==x["active"])
        if not len(rows):
            hit[:,i] = x["stop"][i]
        memo = {}
        for m in range(n):
            u = x["first_request"][i]
            if len(rows):
                u = np.concatenate((u, trace["plans"][m, rows[0]]))
            applied = camera.filtered(u, label)
            key = applied.tobytes()
            if key in memo:
                prev = memo[key]
                hit[m,i], motors[m,i], positions[m,i] = hit[prev,i], motors[prev,i], positions[prev,i]
                continue
            memo[key] = m
            env.reset(seed=11+4*b+i)
            env._set_state(init.copy())
            env._set_goal_state(goal.copy())
            prev = env.agent_position.numpy().astype(float)
            for step, v in enumerate(applied):
                _, _, done, timeout, _ = env.step(v.copy())
                p = env.agent_position.numpy().astype(float)
                check(not timeout and done == bool(torch.norm(env.agent_position-env.target_position)<16.),
                      "Wrong native termination")
                if step < 25:
                    targets[i,step] = (p-prev)/5.
                    prev = p
                    check(done == (not len(rows) and step+1 == x["stop"][i]), "Prefix termination changed")
                else:
                    positions[m,i,step-25] = p
                    motors[m,i,step-25] = v
                if done:
                    hit[m,i] = step+1
                    break
    check(np.array_equal(hit, trace["hit"]) and np.array_equal(motors, trace["motor"])
          and np.array_equal(positions, trace["positions"]), "Changed physical path")
    return targets


def verify_bank(records: dict, index: int, x: dict, trial: dict, model: dict, pred: np.ndarray,
                trace: dict) -> dict:
    u = np.clip(x["first_request"].astype(float), -1., 1.)
    n = x["stop"]
    selections = trial["selected"]
    peak = dict(fit=0., predicted=0., commands=0.)
    cache, choices = {}, {}
    for name, bank in records.items():
        y = exposure(x, "pixels" if name=="pixels" else "q")
        route = trial["route"][name]
        fitted = model["support"][name]
        bank.inspect(index, route, selections, fitted, u, y, n)
        peak["fit"] = max(peak["fit"], check_train(fitted, name, u, y, n, cache))
        selected = selections[name]
        choices[name] = dict(version=selected["version"], pole=selected["pole"], depth=depth(selected),
                             **{k:v for k,v in route.items() if k not in ("panel","slots")},
                             **{k:v for k,v in fitted.items() if k!="versions"})
    check(trace["plans"].shape == (len(METHODS), len(x["active"]), 25, 2)
          and pred.shape == (len(METHODS), 4,13,2), "Missing forecasts or plans")
    solves = {}
    for m, name in enumerate(METHODS):
        a = selections[name]
        masked = u.copy()
        if name == "clear":
            masked[:, :12] = 0.
        path = response(a, masked)[:, 12:]
        peak["predicted"] = max(peak["predicted"], float(np.abs(pred[m]-path).max()))
        for j,i in enumerate(x["active"]):
            key = (j, str(a), name=="clear")
            if key not in solves:
                real = np.zeros_like(u[i]) if name=="clear" else u[i]
                solves[key] = inverse(a, real, x["second_request"][j])
            err = np.abs(solves[key]-trace["plans"][m,j])
            peak["commands"] = max(peak["commands"], float(err.max()))
            check(a["version"] or np.array_equal(x["second_request"][j], trace["plans"][m,j]),
                  "Changed default action")
    check(peak["predicted"] <= 1.e-10 and peak["commands"] <= 2.e-6,
          "Off-protocol forecast or control")
    return dict(choices=choices, peak=peak)


def compare_actions(x: dict, trace: dict, a: int, b: int) -> tuple:
    """A changed nominal command is insufficient. Compare two common executed prefixes."""
    requested, changed, counts = [np.zeros(4, np.int64) for _ in range(3)]
    for j, i in enumerate(x["active"]):
        times = trace["hit"][[a,b], i]
        steps = int(np.where(times, times, 50).min()-25)
        requests = np.clip(trace["plans"][[a,b],j,:steps], -1., 1.)
        issued = trace["motor"][[a,b],i,:steps]
        requested[i] = np.any(requests[0]!=requests[1])
        counts[i] = np.count_nonzero((issued[0]!=issued[1]).any(1))
        changed[i] = counts[i] > 0
    check(np.all(changed <= requested), "Response changed before any command change")
    return requested, changed, counts


def metrics(x: dict, trace: dict, pred: np.ndarray, truth: np.ndarray) -> dict:
    outcomes = trace["hit"]
    methods, delta = {}, {}
    for i,k in enumerate(METHODS):
        err = pred[i]-truth[:,12:]
        scores = {}
        for h in SPANS:
            e = errors(err, np.maximum(x["stop"]-12, 0), h)
            scores[str(h)] = [len(e), float((e*e).sum())]
        methods[k] = dict(hit=outcomes[i].tolist(), forecast=scores)
        for a in ("original", "grow"):
            if k == a:
                continue
            j = METHODS.index(a)
            ask, motion, ticks = compare_actions(x, trace, i, j)
            saved = (outcomes[i]!=0) & (outcomes[j]==0)
            lost = (outcomes[i]==0) & (outcomes[j]!=0)
            check(np.all((saved | lost) <= motion), "Outcome flip without different input")
            delta[k+"-"+a] = dict(requested=int(ask.sum()), changed=int(motion.sum()),
                                  steps=int(ticks.sum()), saved=int(saved.sum()), lost=int(lost.sum()))
    return dict(alive=x["active"].tolist(), stop=x["stop"].tolist(), arms=methods, contrasts=delta)


def grouped(items: list[dict]) -> dict:
    methods, contrasts = {}, {}
    for k in METHODS:
        ends = np.concatenate([v["arms"][k]["hit"] for v in items])
        forecast = {}
        for h in map(str, SPANS):
            n, total = np.sum([v["arms"][k]["forecast"][h] for v in items], axis=0).tolist()
            forecast[h] = [int(n), total/n if n else None]
        entry = dict(hit=int((ends>0).sum()), steps=int(np.where(ends, ends, 50).sum()), forecast=forecast)
        if k in ARMS:
            rows = [a["choices"][k] for a in items]
            entry.update(peak_bytes=max(a["bytes"] for a in rows),
                         peak_with_state=max(a["bytes"]+a["active_state_bytes"] for a in rows),
                         solves=sum(a["solves"] for a in rows),
                         selected=[sum(a["depth"]==d for a in rows) for d in range(5)],
                         switched=sum(a["version"]!=a["old"] for a in rows),
                         dormant=sum(a["dormant"] for a in rows), grew=sum(a["grew"] for a in rows))
        methods[k] = entry
    for k in items[0]["contrasts"]:
        a = {key:sum(r["contrasts"][k][key] for r in items) for key in items[0]["contrasts"][k]}
        contrasts[k] = dict(**a, net=a["saved"]-a["lost"])
    return dict(rows=len(items)*4, survivors=sum(len(v["alive"]) for v in items),
                arms=methods, contrasts=contrasts)


def signflip(counts: list) -> float:
    """Two-sided exact sign randomization of whole streams. Ties count."""
    return sum(abs(np.dot(s, counts))>=abs(sum(counts))
               for s in product((-1,1), repeat=len(counts)))/float(2**len(counts))


def strict_reuse(rows: list) -> list:
    """Require effective prior use, an intervening other condition and own-action change."""
    events = []
    for j,r in enumerate(rows):
        choice = r["choices"]["grow"]
        version = choice["version"]
        if not (choice["dormant"] and version and choice["depth"]):
            continue
        def used(i):
            return rows[i]["choices"]["grow"]["version"] == version
        last = max(i for i in range(j) if used(i))
        effective = [i for i in range(last+1) if used(i) and rows[i]["contrasts"]["grow-original"]["changed"]]
        matching = [i for i in effective if rows[i]["condition"] == r["condition"]]
        gap = any(rows[i]["condition"] != r["condition"] for i in range(last+1, j))
        eff = r["contrasts"]["no_recall-grow"]
        event = dict(batch=r["batch"], condition=r["condition"], version=version,
                     last=rows[last]["batch"], prior=[rows[i]["batch"] for i in matching],
                     gap=gap, changed=eff["changed"], saved=eff["lost"], lost=eff["saved"],
                     verified=bool(matching and effective[0] == matching[0] and gap and eff["changed"]))
        events.append(event)
    return events


def summarize(items: list) -> dict:
    streams, segments, events, flags = [], [], [], []
    for i in range(0,len(items),32):
        seq = items[i:i+32]
        streams.append(grouped(seq))
        events.extend(strict_reuse(seq))
        cuts = [0]+[j for j in range(1,len(seq)) if seq[j]["condition"]!=seq[j-1]["condition"]]+[len(seq)]
        for a,b in zip(cuts[:-1],cuts[1:],strict=True):
            chunk = seq[a:b]
            segments.append(dict(start=i+a, end=i+b, condition=chunk[0]["condition"], **grouped(chunk)))
            for j, r in enumerate(chunk):
                q = r["choices"]["grow"]
                v = q["version"]
                if j and q["dormant"]:
                    support = seq[v-1]["condition"]
                    flags.append(dict(batch=r["batch"], support=support, condition=r["condition"],
                                      off=support!=r["condition"], contrast=r["contrasts"]["no_recall-grow"]))
    complete = grouped(items)
    groups = {}
    for k in sorted(set(v["condition"] for v in items)):
        segment = [v for v in items if v["condition"]==k]
        groups[k] = grouped(segment)
    by_depth = {}
    for d in range(1,5):
        selected = [r for r in items if r["choices"]["grow"]["depth"] >= d]
        by_depth[str(d)] = dict(
            offered=sum(d in r["choices"]["grow"]["available"] for r in items),
            accepted=sum(r["choices"]["grow"]["version"] == r["batch"]%32
                         and r["batch"]%32 != 0 and r["choices"]["grow"]["depth"] == d for r in items),
            promoted=sum(r["choices"]["grow"]["grew"] and r["choices"]["grow"]["depth"] == d
                         for r in items),
            used=len(selected), rows_changed=sum(r["contrasts"]["lower-grow"]["changed"] for r in selected),
            performance=grouped(selected) if selected else None)
    tests = {}
    for k in complete["contrasts"]:
        v = [a["contrasts"][k]["net"] for a in streams]
        tests[k] = dict(deltas=v, p=signflip(v))
    excitation_summary = {}
    for k in items[0]["excitation"]:
        g = [b["excitation"][k] for b in items]
        finite = [x["condition"] for x in g if x["rank"]==10]
        excitation_summary[k] = dict(deficient=len(g)-len(finite), rows=sum(x["rows"] for x in g),
            minimum=np.percentile([x["minimum"] for x in g], [0,50,100]).tolist(),
            condition=np.percentile(finite, [0,50,90,100]).tolist() if finite else None)
    return dict(all=complete, streams=streams, stages=segments, by_condition=groups, depth=by_depth,
                reactivations=events, within_condition_dormant=flags, tests=tests,
                excitation=excitation_summary, peak={k:max(r["peak"][k] for r in items) for k in items[0]["peak"]})


@torch.no_grad()
def main() -> None:
    args, gpu = run.source.options(), run.source.data.setup()
    folder, cache = run.paths(args.pilot)
    cfg, env_cfg, src = run.parent(args.pilot, gpu)
    record = signed(folder/"submitted.json")
    check(cfg == read(folder/"design.json") and record["design"] == sha(folder/"design.json")
          and cfg["batches"] == len(record["batches"]), "Stale submission")
    rows = []
    with h5py.File(run.source.data.DB, "r", swmr=True) as f, run.source.native.simulator("tworoom") as env:
        camera.schedule(env_cfg, f)
        for b, label in enumerate(env_cfg["channels"]):
            if b%32 == 0:
                records = {name:CheckBank(name) for name in ARMS}
            tag = f"{b:03d}"
            trial_path, path = [folder/k/(tag+".json") for k in ("forecast","batches")]
            trial, model = signed(trial_path), signed(path)
            check(record["batches"][tag]==sha(path) and trial["batch"]==model["batch"]==b
                  and trial["design"]==model["design"]==record["design"]
                  and model["input"]==src[-1]["batches"][tag] and model["forecast"]==sha(trial_path),
                  "Missing plan or forecast")
            item, x = camera.get(*src, b)
            output = run.archive.retrieve(cache/(tag+".npz"), model["arrays"])
            pred = run.archive.retrieve(cache/(tag+"-forecast.npz"), trial["arrays"])["predicted"]
            check(model["plans"] == digest(output["plans"]), "Changed intervention")
            reviewed = verify_bank(records, b%32, x, trial, model, pred, output)
            origins = env_cfg["origins"][4*b:4*b+4]
            frames, p, signals = camera.replay(env, f, origins, b, label, x)
            check(all(digest(a)==item["history"][k] for a,k in
                      zip((frames,p,signals),("frames","positions","signals"),strict=True)), "Wrong prefix")
            truth = replay(env, f, origins, b, label, x, output)
            conditioning = {f"{t}-{step}":excitation(x["first_request"], x["stop"], t, step)
                            for t in (12,25) for step in (1,5)}
            rows.append(dict(batch=b, condition=label, excitation=conditioning,
                             **reviewed, **metrics(x,output,pred,truth)))
            if (b+1)%8==0 or args.pilot:
                print("Reconstructed actuator batch", tag, flush=True)
    run.seal(folder/"rows.json", dict(source=sha(folder/"submitted.json"), batches=rows), args.verify)
    run.seal(folder/"audit.json", dict(submitted=sha(folder/"submitted.json"), rows=sha(folder/"rows.json"),
             **summarize(rows)), args.verify)
    print("Reconstructed causal decisions", len(rows), len(METHODS))


if __name__ == "__main__":
    main()
