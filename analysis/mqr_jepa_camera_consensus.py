"""Verify causal camera routing, unbroken slot histories and physical actions."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_camera_memory as past
from analysis import mqr_jepa_camera_replay as reference
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from analysis.mqr_jepa_intact_recovery import initial_states, simulate
from experiments import mqr_jepa_camera_consensus as run

OUTPUT = run.data.OUT/"consensus_checked.json"
ARMS, ROUTERS = run.rule.ARMS, run.rule.ROUTERS


def cone(angles: list, evidence: np.ndarray, fraction: float = 1/3., cap: float = 5.) -> np.ndarray:
    """Independent nearest-neighbor implementation in degrees, per observation."""
    deg = np.degrees(angles)
    picks = []
    for samples in evidence.T:
        phase = np.angle(samples, deg=True)
        if min(abs(samples)) < .50 or max(abs(phase)) > 50.:
            picks.append(-1)
            continue
        j = int(np.argmin(abs(deg-phase[0])))
        limit = min([cap]+[fraction*abs(a-deg[j]) for i, a in enumerate(deg) if i != j])
        picks.append(j if np.all(abs(phase-deg[j]) <= limit) else -1)
    return np.asarray(picks)


def check_proposals(fields: dict, plans: dict, stats: np.ndarray, w: np.ndarray,
                    bank: reference.Reconstruct, batch: int) -> dict:
    """Rebuild angles and physical actions without querying the torch controller."""
    ids = fields["slots"]
    physical = inverse_transform(fields["commands"], stats)
    ref = physical[100:]
    if not batch:
        check((plans["physical"] == ref[None]).all() and len(plans) == 1, "Cold intervention")
        return dict(angle=0., command=0.)
    z, p = fields["start"][ids].astype(float), fields["path"][ids, -1].astype(float)
    obs, target = fields["start"][100:].astype(float), fields["goal"][100:].astype(float)
    sigma = np.sqrt((stats[1]**2).mean())
    a = physical[ids].astype(float).sum(1)
    q, measured = a+(obs-p)@w, (obs-z)@w
    signals = np.stack([reference.signal(x, a, sigma) for x in (q, measured)])
    appearance = np.column_stack((fields["rgb_mean"][ids], fields["borders"][ids]))
    old, match = bank.choose(signals[0], appearance)
    gap = np.linalg.norm(q-measured, axis=1)/np.maximum(5*sigma, np.linalg.norm(a, axis=1))
    check(abs(signals-reference.complex_xy(plans["evidence"])).max() < 1.e-8
          and abs(gap-plans["decoder"]).max() < 1.e-8, "Unmatched evidence")
    keys = dict(bank=match[:, 0], consensus=cone(bank.angles, signals),
                narrow=cone(bank.angles, signals, 1/5, 3.), wide=cone(bank.angles, signals, .45, 7.5),
                predicted=cone(bank.angles, signals[:1]), measured=cone(bank.angles, signals[1:]),
                decoder=np.where(gap <= .1, match[:, 0], -1))
    check(np.array_equal(np.stack([keys[k] for k in ROUTERS]), plans["slots"]), "Different slot access")
    ok = np.stack([reference.accepted(x) for x in signals])
    fused = np.angle((signals*ok).sum(0))
    instant = old["instant"]
    turns = dict(neutral=old["neutral"], instant=instant, instant_combined=fused,
                 instant_measured=np.where(ok[1], np.angle(signals[1]), 0.), symmetric=old["symmetric"])
    for name, choices in keys.items():
        turns[name] = np.array([bank.angles[j] if j >= 0 else instant[i] for i, j in enumerate(choices)])
    ix = keys["consensus"]
    nonzero = ix > 0
    sleeping = nonzero & (ix != bank.active)
    check(np.all(ix[nonzero] == match[nonzero, 0]), "Original slots do not cover matched slots")
    main = turns["consensus"]
    turns.update(only_zero=np.where(ix == 0, 0., instant), only_old=np.where(nonzero, main, instant),
                 clear=np.where(sleeping, 0., main), clear_all=np.where(nonzero, 0., main),
                 replace=np.where(sleeping, instant, main))
    diff = np.stack([turns[k] for k in ARMS[1:]]) - plans["radians"]
    check(np.abs(diff).max() < 1.e-7 and np.array_equal(ref, plans["physical"][0]), "Old slot use changed")
    correction = (target-obs)@w - ref.astype(float).sum(1)
    tail = ref.astype(float)
    tail[:, 10:] += (correction/np.maximum(15., np.linalg.norm(correction, axis=1, keepdims=True)/sigma))[:, None]
    moved = reference.complex_xy(tail.astype(np.float32))
    error = 0.
    for j, name in enumerate(ARMS[1:], 1):
        out = moved*np.exp(1.j*turns[name][:, None])
        actual = np.stack((out.real, out.imag), 2).astype(np.float32)
        error = max(error, float(abs(plans["physical"][j]-actual).max()))
    check(error < 1.e-5, "Different command after rotation")
    return dict(angle=float(abs(diff).max()), command=error)


def replay(item: tuple) -> dict:
    """All plans are sealed. A repeated command sequence shares its exact physical response."""
    initial, reset, commands, early, proposed = item
    if early:
        ok, step = simulate(initial, reset, commands, np.full_like(commands, np.nan))
        check(ok and step == early and proposed is None, "False early termination")
        return dict(early=int(early))
    identical, results = {}, {}
    for arm, plan in zip(ARMS, proposed, strict=True):
        key = plan.tobytes()
        if key not in identical:
            success, stop = simulate(initial, reset, commands, plan)
            check(stop > 25, "Unexpected first plan termination")
            identical[key] = dict(success=bool(success), stop=stop, issued=digest(plan[:stop-25]))
        results[arm] = identical[key]
    return dict(early=0, results=results)


def count(rows: list, base: str) -> dict:
    if not rows:
        return dict(n=0)
    flags = np.asarray([[1 if r["early"] else r["results"][k]["success"] for k in ARMS] for r in rows], int)
    changes = flags-flags[:, [ARMS.index(base)]]
    weight = np.asarray([r["weight"] for r in rows])
    totals = np.stack([changes[weight == w].sum(0) for w in TRAIN])
    signs = np.array(list(product((-1, 1), repeat=3)))
    values = (abs(signs@totals) >= abs(totals.sum(0))).mean(0)
    return dict(n=len(rows), methods={m: dict(success=int(flags[:, j].sum()),
                gain=int(changes[:, j].sum()), rescued=int((changes[:, j] > 0).sum()),
                harmed=int((changes[:, j] < 0).sum()), weights=totals[:, j].tolist(), p=float(values[j]),
                changed=sum(differs(r, m, base) for r in rows))
                for j, m in enumerate(ARMS)})


def differs(r: dict, method: str, reference: str) -> bool:
    if r["early"]:
        return False
    a, b = r["results"][method], r["results"][reference]
    check(a["issued"] != b["issued"] or a == b, "Same execution but different outcome")
    return a["issued"] != b["issued"]


def analyze_intervals(rows: list, snapshots: list, created: list, order: str) -> tuple[dict, list]:
    """Use only the nominated router for its past, intervening and current decisions."""
    origin = {i: order[t] if order[t-1] == order[t] else "?" for i, t in enumerate(created) if i}
    for row in rows:
        t = row["batch"]
        row["view"] = order[t]
        earlier = [j for j in range(t) if order[j] == order[t]]
        row["revisit"] = bool(order[t] != "A" and earlier and earlier[-1] < t-1)
        row["labels"] = {}
        if row["early"] or not t:
            continue
        for method, j in row["slots"].items():
            active = snapshots[t]["before"]["adaptive"]["active"]
            previous = [idx for idx in origin if created[idx] < t and origin[idx] == order[t]]
            ok = bool(j > 0 and origin[j] == order[t])
            item = dict(opportunity=bool(previous), wrong=bool(j > 0 and not ok), hit=ok,
                        refused=j < 0, dormant=bool(j > 0 and j != active))
            row["labels"][method] = item
            if not (row["revisit"] and ok and item["dormant"]):
                continue
            born = created[j]
            lo = earlier[-1]
            before = [r for r in rows if born < r["batch"] <= lo and order[r["batch"]] == order[t]
                      and r.get("slots", {}).get(method) == j]
            stamp = past.revision_id(snapshots[born]["after"]["adaptive"]["slots"][j])
            check(all(past.revision_id(s["after"]["adaptive"]["slots"][j]) == stamp
                      for s in snapshots[born:t+1]), "Slot changed on return")
            missed = sum(r.get("slots", {}).get(method) == j for r in rows if lo < r["batch"] < t)
            active_between = sum(snapshots[m]["after"]["adaptive"]["active"] == j for m in range(lo+1, t))
            warm = any(differs(r, method, "neutral") for r in before)
            loose = bool(warm and differs(row, method, "neutral"))
            if method == "consensus":
                check(differs(row, method, "clear") == differs(row, method, "neutral")
                      and differs(row, method, "replace") == differs(row, method, "instant"),
                      "Unmatched dormant interventions")
            strict = loose and not missed
            actual = strict and differs(row, method, "instant") and any(
                differs(r, method, "instant") and differs(r, method, "neutral") for r in before)
            item.update(version=stamp, prior_uses=len(before), middle=missed, activated=active_between,
                        warm=warm, loose=loose, strict=strict, strict_instant=actual,
                        silent=bool(actual and not active_between))
    result, intervals = {}, []
    for method in ROUTERS:
        labels = [r["labels"][method] for r in rows if method in r["labels"]]
        result[method] = dict(queries=len(labels), **{p: sum(bool(v.get(p)) for v in labels)
             for p in ("opportunity", "wrong", "hit", "refused", "dormant", "loose", "strict",
                       "strict_instant", "silent")})
        for t in sorted({r["batch"] for r in rows if r["revisit"]}):
            end = max(m for m in range(t) if order[m] == order[t])
            slot = next(i for i, v in origin.items() if v == order[t] and created[i] < t)
            sample = [r["labels"][method] for r in rows if r["batch"] == t and method in r["labels"]]
            margins = [r for r in rows if end < r["batch"] < t and method in r["labels"]]
            intervals.append(dict(weight=rows[0]["weight"], router=method, batch=t, slot=slot,
                                  view=order[t], eligible=len(sample), middle_queries=len(margins),
                                  errors=sum(r["slots"][method] == slot for r in margins),
                                  **{k: sum(bool(v.get(k)) for v in sample)
                                     for k in ("hit", "wrong", "refused", "loose", "strict",
                                               "strict_instant", "silent")}))
    return result, intervals


def random_selection(rows: list) -> dict:
    """Expected effect of matching nonzero coverage, keeping zero-slot decisions fixed."""
    net, wins, losses, count_selected = 0., 0., 0., 0
    for w in TRAIN:
        for b in range(1, 12):
            choices = [r for r in rows if not r["early"] and r["batch"] == b
                       and r["weight"] == w and r["slots"]["bank"] > 0]
            if not choices:
                continue
            n = sum(r["slots"]["consensus"] > 0 for r in choices)
            f = n/len(choices)
            delta = np.asarray([int(r["results"]["bank"]["success"])-int(r["results"]["instant"]["success"])
                                for r in choices])
            count_selected += n
            wins += float(f*(delta > 0).sum())
            losses += float(f*(delta < 0).sum())
            net += float(f*delta.sum())
    return dict(nonzero=count_selected, expected_gain=net, expected_rescue=wins, expected_harm=losses)


def audit_stream(name: str, w: int, known: dict, original: dict, commits: list,
                 tables: dict, pool: ProcessPoolExecutor) -> tuple:
    label = f"{name}-{w}"
    order = run.base.SCHEDULES[name]
    previous = [r for r in original["rows"] if r["weight"] == w]
    check(len(commits) == len(known["decisions"]) == 12 and len(previous) == 1200, "Censored study")
    rows, stats, refs = [], [], {}
    for i, (entry, batch) in enumerate(zip(known["decisions"], commits, strict=True)):
        key = entry["input"]
        check(key == batch["input"] and entry["name"] == batch["tag"] == f"{label}-{i:02d}"
              and (not i or entry["before"] == known["decisions"][i-1]["after"]),
              "Mismatched context snapshot")
        meta = tables[key]
        old = run.base.load(entry["name"], entry["arrays"])
        new = run.load(batch["tag"], batch["arrays"])
        scale = np.asarray(meta["scale"])
        fields = run.data.load(key, meta)
        if not i:
            heads, _ = reference.readout(fields, scale, known, label)
        stats.append(check_proposals(fields, new, scale, heads["adaptive"], refs.get("adaptive"), i))
        reference.audit_step(fields, meta, entry, old, heads, refs, i)
        for keyname in ("frozen", "neutral", "instant", "symmetric", "bank"):
            check(np.array_equal(new["physical"][ARMS.index(keyname)], old["physical"][past.ARMS.index(keyname)]),
                  "Control drift")
        initial = initial_states({"starts": meta["origins"]}, run.data.HOME)
        prefix = inverse_transform(fields["commands"][:100], scale)
        live = {slot: j for j, slot in enumerate(fields["slots"])}
        payload = [(x, meta["draw"]+j, prefix[j], meta["stops"][j],
                    new["physical"][:, live[j]] if j in live else None) for j, x in enumerate(initial)]
        for slot, outcome in enumerate(pool.map(replay, payload, chunksize=3)):
            old_row = previous[100*i+slot]
            check((old_row["batch"], old_row["position"], old_row["source"], old_row["step"],
                   old_row["view"], old_row["early"]) == (i, slot, *meta["origins"][slot], order[i], outcome["early"]),
                  "Source or stop mismatch")
            if not outcome["early"]:
                for arm in ("frozen", "neutral", "instant", "bank", "symmetric"):
                    check(all(old_row["results"][arm][k] == v for k, v in outcome["results"][arm].items()),
                          "Paired Direct or previous decision changed")
                if i:
                    outcome["slots"] = dict(zip(ROUTERS, new["slots"][:, live[slot]].tolist(), strict=True))
                    outcome["active"] = entry["before"]["adaptive"]["active"]
                    outcome["after"] = entry["after"]["adaptive"]["active"]
            rows.append(dict(source=old_row["source"], batch=i, position=slot, weight=w, **outcome))
        print("Verified camera selection", label, i, flush=True)
    routes, intervals = analyze_intervals(rows, known["decisions"], refs["adaptive"].created, order)
    return rows, routes, intervals, stats


def audit(workers: int) -> dict:
    design = read(run.OUTPUT)
    known = read(run.base.OUTPUT)
    prior = read(past.OUTPUT)
    tables = read(run.data.OUTPUT)["cells"]
    check(design["code"] == run.versions() and design["arms"] == list(ARMS)
          and design["routers"] == list(ROUTERS) and known["code"] == run.base.versions(), "Method mismatch")
    result = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for name in run.base.SCHEDULES:
            full, reports, periods, checks = [], {}, [], []
            for w in TRAIN:
                key = f"{name}-{w}"
                rows, reports[str(w)], samples, stats = audit_stream(
                    name, w, known["streams"][key], prior["streams"][name], design["streams"][key], tables, pool)
                full.extend(rows)
                periods.extend(samples)
                checks.extend(stats)
            rev = [r for r in full if r["revisit"]]
            check(len(full) == len({(r["weight"], r["source"]) for r in full}) == 3600
                  and len(rev) == (0 if name == "stable" else 600), "Incomplete schedule")
            groups = {"all": full, "revisit": rev}
            for field in ("loose", "strict", "strict_instant", "silent"):
                groups[field] = [r for r in rev if r["labels"].get("consensus", {}).get(field)]
                matched = [r for r in rev if r["labels"].get("bank", {}).get(field)]
                if field in ("loose", "strict"):
                    check(len(matched) == prior["streams"][name]["summary"]["flow"][field],
                          "Changed prior strict attribution")
            counts = {k: {m: count(g, m) for m in ("consensus", "instant", "frozen", "only_zero", "replace")}
                      for k, g in groups.items()}
            result[name] = dict(rows=full, summary=counts, checks=checks, intervals=periods,
                                routes=reports, random=random_selection(full))
    hashes = {str(p.relative_to(ROOT)): run.data.e1.sha256_file(p)
              for p in (Path(__file__), Path(reference.__file__), past.OUTPUT, run.OUTPUT)}
    return dict(schedules=result, code=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    check(1 <= args.workers <= 12, "Invalid fork pool")
    run.data.frames.save(OUTPUT, audit(args.workers), args.verify)
    print("Checked consensus for 10800 camera cases")
