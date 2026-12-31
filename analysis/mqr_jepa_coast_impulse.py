"""Rebuild fit-only Reacher compensation and compare the inputs that reached the two motors."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_hidden_velocity import branch
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_kernel_adjoint import independent_path
from experiments import mqr_jepa_coast_impulse as run

src, sha = run.src, run.sha


def alternative(plan: np.ndarray, total: np.ndarray, recent: np.ndarray, slot: int) -> dict:
    """Rebuild one 25-step plan per intervention from scalar 2-vector arithmetic."""
    remaining = total-recent
    rng = np.random.default_rng([81683, slot])
    angle = 2*np.pi*rng.random()
    other = np.hypot(*remaining)*np.array([np.cos(angle), np.sin(angle)])
    out = {"direct": plan}
    for name, s, first, n in (("residual", remaining, 0, 5), ("full", total, 0, 5),
                              ("short", recent, 0, 5), ("opposite", -remaining, 0, 5),
                              ("full_opposite", -total, 0, 5), ("half", remaining/2, 0, 5),
                              ("full_half", total/2, 0, 5), ("pulse", remaining, 0, 1),
                              ("late", remaining, 20, 5), ("random", other, 0, 5)):
        revised = plan.astype(np.float64)
        revised[first:first+n] -= s/max(n, np.linalg.norm(s)/.12)
        out[name] = revised.astype(np.float32)
    return out


def impact(u: np.ndarray, ref: np.ndarray, stop: int, ref_stop: int) -> dict:
    """Count issued and clipped changes only while both physical trajectories are alive."""
    end = min(stop, ref_stop)-25
    check(1 <= end <= 25 and u.shape == ref.shape == (25, 2), "Invalid common survival interval")
    diff = np.linalg.norm(u[:end].astype(float)-ref[:end], axis=1)
    force = np.linalg.norm(np.clip(u[:end].astype(float), -1., 1.)-np.clip(ref[:end], -1., 1.), axis=1)
    check(diff.max() < .120001 and (force <= diff+1.e-12).all(), "Improper action or motor limit")
    return dict(requests=int((diff > 0).sum()), motors=int((force > 0).sum()),
                first=26+int(np.argmax(force > 0)) if force.any() else 0,
                peak=float(force.max()), clipped=int((force < diff).sum()))


def actuators(env) -> None:
    import mujoco
    m = env.env.physics.model
    blocked = sum(int(getattr(mujoco.mjtDisableBit, "mjDSBL_"+s))
                  for s in ("CLAMPCTRL", "ACTUATION", "DAMPER"))
    check(not (m.opt.disableflags & blocked) and m.actuator_ctrllimited.all()
          and (m.actuator_ctrlrange == [[-1., 1.], [-1., 1.]]).all()
          and (m.actuator_gainprm[:, 0] == 1.).all() and not m.actuator_biasprm.any()
          and (m.actuator_gear[:, 0] == .05).all() and (m.dof_damping == .01).all()
          and m.opt.timestep == .02 and env.action_repeat == 2, "Unexpected motor response")


def ticks(env, stop: int, hit: bool) -> int:
    """Count native .02 s ticks, including an internal hit in the middle of a request."""
    elapsed = env.env.physics.data.time
    count = int(round(elapsed/.02))
    check(abs(count*.02-elapsed) < 1.e-12 and 2*stop-int(hit) <= count <= 2*stop,
          "Unexpected internal stop")
    return count


def audit_cell(item: tuple) -> tuple:
    job, cache, _ = item
    v, k, w, first, source, batch, origins = job
    check(k.startswith(("fit-", "pilot-")), "Forbidden source in fit study")
    key = f"{v}-{k}"
    folder = cache.parent if cache.name == "cache" else src.BASE/"impulse"
    record = read(folder/"submitted.json")["cells"][key]
    obs = src.load(source/"visible"/k, batch["policy"])
    evidence = src.load(source/"evidence"/k, batch["evidence"])
    submitted = src.load(cache/key, record["arrays"])
    slots = np.flatnonzero(~evidence["hit"])
    check(record["weight"] == w and digest(np.array(origins)) == record["starts"]
          and np.array_equal(slots, obs["slots"]) and submitted["plans"].shape == (len(slots), 11, 25, 2)
          and submitted["plans"].dtype == np.float32, "Wrong input batch")
    rows, live = [], {int(slot): j for j, slot in enumerate(slots)}
    with h5py.File(src.SOURCE, "r", swmr=True) as f, run.prior.native.simulator("reacher") as env:
        env.reset(seed=11)
        actuators(env)
        for i, (ep, t) in enumerate(origins):
            p = int(np.asarray(f["ep_offset"][ep]).item())+t
            seed, commands = 11+i, obs["command"][i]
            row = dict(origin=[ep, t], slot=first+i, weight=w, responses={})
            rows.append(row)
            if i not in live:
                hit, path = independent_path(env, "reacher", f, p, commands, seed)
                check(hit and len(path) == evidence["stop"][i]
                      and np.array_equal(path, evidence["path"][i, :len(path)]), "Changed early hit")
                row.update(hit=True, stop=len(path), ticks=ticks(env, len(path), True), issued=digest(commands[:len(path)]))
                continue
            j = live[i]
            initial = (f["qpos"][p], f["qvel"][p], f["qpos"][p+25])
            short, _, _, _ = branch(env, "reacher", initial, seed, commands, 20, np.zeros(2), 25)
            matrix = evidence["inertia"][j]
            total = matrix @ evidence["velocity"][j]/.002
            recent = matrix @ short/.002
            check(np.array_equal(submitted["short_velocity"][j], short)
                  and np.allclose(total, submitted["total"][j], atol=5.e-15, rtol=1.e-14)
                  and np.allclose(recent, submitted["recent"][j], atol=5.e-15, rtol=1.e-14),
                  "Shadow or joint momentum discrepancy")
            nominal = obs["queue"][j]
            plans = alternative(nominal, total, recent, first+i)
            check(tuple(plans) == run.ARMS, "Unknown control")
            for a, (name, plan) in enumerate(plans.items()):
                actual = submitted["plans"][j, a]
                check(np.array_equal(plan, actual), "Revised dispatch differs")
                sequence = np.vstack([commands, actual])
                hit, track = independent_path(env, "reacher", f, p, sequence, seed)
                stop = len(track)
                check(25 < stop <= 50 and (hit or stop == 50) and hit == submitted["hit"][j, a]
                      and stop == submitted["stop"][j, a]
                      and np.array_equal(track, submitted["trajectory"][j, a, :stop])
                      and not submitted["trajectory"][j, a, stop:].any()
                      and np.array_equal(track[:25], evidence["path"][i]), "Different first physical hit")
                elapsed = ticks(env, stop, bool(hit))
                if not a:
                    check(hit == evidence["success"][j] and stop == evidence["finish"][j]
                          and np.array_equal(track, evidence["trajectory"][j, :stop]), "Direct mismatch")
                    row.update(hit=bool(hit), stop=stop, ticks=elapsed)
                delta = impact(actual, nominal, stop, row["stop"])
                if not delta["motors"]:
                    check((hit, stop, elapsed) == (row["hit"], row["stop"], row["ticks"]) and
                          np.array_equal(track, evidence["trajectory"][j, :stop]), "Uncaused response")
                row["responses"][name] = dict(hit=bool(hit), stop=stop, ticks=elapsed, issued=digest(sequence[:stop]),
                                              actuator=digest(np.clip(sequence[:stop], -1., 1.)), **delta)
    return key, rows


def totals(rows: list, names: tuple) -> dict:
    """Every arm inherits the hits in the first segment, including step 25."""
    check(all((r["stop"] > 25) == bool(r["responses"]) for r in rows), "Wrong decision boundary")
    base = np.array([r["hit"] for r in rows], bool)
    out = {}
    for name in names:
        trials = [r["responses"].get(name, r) for r in rows]
        hit = np.array([x["hit"] for x in trials], bool)
        out[name] = dict(success=int(hit.sum()), gained=int((~base & hit).sum()),
                         lost=int((base & ~hit).sum()), net=int(hit.sum()-base.sum()),
                         requests=sum(x.get("requests", 0) > 0 for x in trials),
                         motors=sum(x.get("motors", 0) > 0 for x in trials),
                         clipped=sum(x.get("clipped", 0) > 0 for x in trials),
                         changed_stop=sum(x["stop"] != r["stop"] for x, r in zip(trials, rows, strict=True)),
                         changed_ticks=sum(x["ticks"] != r["ticks"] for x, r in zip(trials, rows, strict=True)),
                         final=sum(x["hit"] and x["stop"] == 50 for x in trials))
    return dict(n=len(rows), late_live=sum(r["stop"] > 45 for r in rows), live=sum(bool(r["responses"]) for r in rows), direct=int(base.sum()), arms=out)


def verify(args) -> None:
    folder, _ = run.roots(args.pilot)
    spec = run.design(args.pilot)
    book = src.signed(folder/"submitted.json")
    check(read(folder/"design.json") == spec and book["design"] == sha(folder/"design.json"),
          "Stale controls")
    cells = run.mapped(audit_cell, args)
    check(book == src.signed(folder/"submitted.json") and book["cells"].keys() == cells.keys()
          and spec == run.design(args.pilot), "Missing verified cells")
    n = src.COUNT["pilot" if args.pilot else "fit"]
    summaries, assignments = {}, []
    for v in run.VERSIONS:
        rows = [r for k, group in sorted(cells.items()) if k.startswith(v+"-") for r in group]
        check([r["slot"] for r in rows] == list(range(n)) and
              len({r["origin"][0] for r in rows}) == n, "Unmatched sources")
        assignments.append([(r["origin"], r["weight"]) for r in rows])
        weights = {str(w):totals([r for r in rows if r["weight"] == w], run.ARMS) for w in TRAIN}
        check(all(x["n"]*3 == n for x in weights.values()), "Unbalanced checkpoints")
        summaries[v] = dict(overall=totals(rows, run.ARMS), weights=weights)
    check(assignments[0] == assignments[1], "E1 and E5 sources differ")
    support = {a:[v for v, x in summaries.items() if x["overall"]["arms"][a]["net"] > 0]
               for a in ("residual", "full")}
    src.seal(folder/"effects.json", dict(source=sha(folder/"submitted.json"), summary=summaries,
             support=support, cells=cells), args.verify)
    print("Verified true-state momentum controls", len(cells))


if __name__ == "__main__":
    verify(run.diagnostics.options())
