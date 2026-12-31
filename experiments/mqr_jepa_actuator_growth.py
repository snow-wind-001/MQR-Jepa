"""Prequential order selection and physical execution on signed LeWM TwoRoom plans."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_actuator_stream as acquire
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_actuator_stream as source
from mqr.jepa import response_order as ro

METHODS, ARMS = ro.METHODS, ro.ARM_NAMES
archive, seal = source.archive, source.seal


def paths(pilot: int) -> tuple[Path, Path]:
    return source.paths(pilot, "growth")


def parent(pilot: int, gpu: str) -> tuple:
    folder, cache = source.paths(int(bool(pilot)))
    record = signed(folder/"submitted.json")
    config = read(folder/"design.json")
    check(signed(folder/"audit.json")["submitted"] == sha(folder/"submitted.json")
          and record["design"] == sha(folder/"design.json") and config["gpu"] == gpu
          and all(sha(ROOT/k) == v for k,v in config["code"].items()), "Unverified plans")
    refs = (Path(__file__), Path(ro.__file__), ROOT/"analysis/mqr_jepa_actuator_growth.py",
            ROOT/"analysis/mqr_jepa_actuator_growth_protocol.md", ROOT/"test_mqr_jepa_actuator_growth.py",
            ROOT/"test_mqr_jepa_response_order.py")
    cfg = dict(pilot=pilot, gpu=gpu, parent=sha(folder/"audit.json"), batches=len(record["batches"]),
               methods=list(METHODS), reset=32, cut=ro.CUT, horizons=list(ro.HORIZONS),
               code={str(p.relative_to(ROOT)):sha(p) for p in refs})
    return cfg, config, (folder, cache, record)


def evidence(x: dict, end: int) -> tuple[np.ndarray, dict, np.ndarray]:
    """Copy at most the actually observed prefix. No shared views or packed lengths escape."""
    check(end in (ro.CUT, 25) and x["stop"].shape == (4,) and np.all(x["stop"] >= 1)
          and np.all(x["stop"] <= 25), "Bad exposure interval")
    lengths = np.minimum(x["stop"], end)
    y = {k:np.zeros((4, end, 2)) for k in ("q", "pixels")}
    u = x["first_request"][:, :end].astype(float).clip(-1., 1.)
    start = 4
    for i, (stop, n) in enumerate(zip(x["stop"], lengths, strict=True)):
        for key in y:
            series = np.vstack((x[key][i], x[key][start:start+n])).astype(float)
            y[key][i, :n] = np.diff(series, axis=0)/(5. if key == "pixels" else 1.)
        u[i, n:] = 0.
        start += stop
    return u, y, lengths


def select(banks: dict, history: dict, prefix: tuple) -> tuple[dict, dict]:
    """Return all decisions before the suffix, active set and new plan can be observed."""
    u, data, n = prefix
    records, slots = {}, {"original":ro.IDENTITY}
    for name, bank in banks.items():
        y = data["pixels" if name == "pixels" else "q"]
        previous = bank.highest
        can_try = [v.depth for v in bank.pending]
        result = bank.choose(u, y, n)
        s = result.used
        slots[name] = s
        records[name] = dict(old=result.old, dormant=result.was_dormant, grew=result.grew,
                             before=previous, highest=bank.highest, available=can_try,
                             panel=[list(v) for v in result.panel], slots=sorted(bank.stored))
        if name == "grow":
            slots.update(no_recall=result.without_recall, drop=s.remove_last(), clear=s, lower=s)
            if s.depth and n.max() >= max(ro.HORIZONS):
                alternatives = [v for v in history[s.version] if v.depth < s.depth]
                slots["lower"] = min(alternatives, key=lambda a:(
                    ro.score(ro.predict(a, u), y, n).mean(), a.depth, a.pole))
    check(set(slots) == set(METHODS), "Missing intervention")
    return records, slots


def forecast(slots: dict, queue: np.ndarray) -> np.ndarray:
    """Predict all 13 subsequent displacements given only the originally queued requests."""
    check(queue.shape == (4, 25, 2), "Expected the complete initial queue")
    u = queue.astype(float).clip(-1., 1.)
    cold = u.copy()
    cold[:, :ro.CUT] = 0.
    return np.stack([ro.predict(slots[k], cold if k == "clear" else u)[:, ro.CUT:] for k in METHODS])


def revise(slots: dict, first: np.ndarray, active: np.ndarray, nominal: np.ndarray) -> np.ndarray:
    check(nominal.shape == (len(active), 25, 2), "One plan per survivor")
    output = np.empty((len(METHODS), *nominal.shape), dtype=np.float32)
    for j, i in enumerate(active):
        solved = {}
        for m, name in enumerate(METHODS):
            slot = slots[name]
            key = (slot.version, slot.pole, slot.beta.tobytes(), name == "clear")
            if key not in solved:
                past = np.zeros_like(first[i]) if name == "clear" else first[i]
                solved[key] = ro.correct(slot, past, nominal[j])
            output[m, j] = solved[key]
    return output


def train(banks: dict, history: dict, support: tuple, device: str) -> dict:
    """Fit only on delivered front segments. Reuse identical solves across comparisons."""
    u, data, n = support
    computed, records = {}, {}
    for name, bank in banks.items():
        view = "pixels" if name == "pixels" else "q"
        orders, poles = bank.search
        key = view, orders, poles, bank.completed+1
        if key not in computed:
            computed[key] = ro.fit_profiles(u, data[view], n, orders, poles, bank.completed+1,
                                            device=device)
        candidates = computed[key]
        bank.stage(candidates)
        if name == "grow":
            history[bank.completed] = candidates
        count = sum(len(poles) if d else 1 for d in orders)
        records[name] = dict(versions=[m.pack() for m in candidates], fits=count, solves=6*count,
                             bytes=bank.nbytes, active_state_bytes=4*2*8*bank.stored[bank.active].depth)
    return records


def execute(env, f, origins: list, batch: int, mode: str, x: dict, proposals: np.ndarray) -> dict:
    """Replay the prefix and use the uninterrupted channel. Reuse only identical applied plans."""
    size = len(METHODS)
    hit = np.zeros((size, 4), dtype=np.int64)
    motor = np.zeros((size, 4, 25, 2), dtype=np.float32)
    positions = np.zeros_like(motor)
    for i, pair in enumerate(origins):
        start = source.native.initial("tworoom", f, pair)
        first = x["first_request"][i]
        if i not in x["active"]:
            hit[:, i] = x["stop"][i]
            continue
        j = int(np.flatnonzero(x["active"] == i)[0])
        check(x["stop"][i] == 25, "Premature second request")
        seen = {}
        for m in range(size):
            a = source.applied(np.vstack((first, proposals[m, j])), mode)
            key = a.tobytes()
            if key in seen:
                k = seen[key]
                hit[m, i], motor[m, i], positions[m, i] = hit[k, i], motor[k, i], positions[k, i]
                continue
            seen[key] = m
            source.native.reset(env, "tworoom", start, 11, 4*batch+i)
            for t, v in enumerate(a):
                _, _, done, timeout, _ = env.step(v.copy())
                check(not timeout and not (done and t < 25), "Changed prefix")
                if t >= 25:
                    motor[m, i, t-25] = v
                    positions[m, i, t-25] = env.agent_position.numpy()
                if done:
                    hit[m, i] = t+1
                    break
    return dict(hit=hit, motor=motor, positions=positions)


@torch.no_grad()
def main() -> None:
    args, gpu = source.options(), source.data.setup()
    folder, cache = paths(args.pilot)
    cfg, env_cfg, src = parent(args.pilot, gpu)
    seal(folder/"design.json", cfg, False)
    stamp, receipts = sha(folder/"design.json"), {}
    with h5py.File(source.data.DB, "r", swmr=True) as f, source.native.simulator("tworoom") as env:
        for b in range(cfg["batches"]):
            if b % cfg["reset"] == 0:
                banks, history = {k:ro.Bank(k) for k in ARMS}, {}
            tag = f"{b:03d}"
            item, x = acquire.get(*src, b)
            routing, slots = select(banks, history, evidence(x, ro.CUT))
            predicted = forecast(slots, x["first_request"].copy())
            trial = folder/"forecast"/(tag+".json")
            sign = archive.retain(cache/(tag+"-forecast.npz"), dict(predicted=predicted), args.verify)
            seal(trial, dict(batch=b, design=stamp, route=routing, arrays=sign,
                             selected={k:v.pack() for k,v in slots.items()}), args.verify)
            proposals = revise(slots, x["first_request"], x["active"], x["second_request"])
            trained = train(banks, history, evidence(x, 25), "cuda:0")
            origins = env_cfg["origins"][4*b:4*b+4]
            path = folder/"batches"/(tag+".json")
            pre = dict(batch=b, design=stamp, forecast=sha(trial), support=trained,
                       input=src[2]["batches"][tag], plans=digest(proposals))
            ready = path.with_suffix(".verified.json") if args.verify else path
            if args.resume and ready.exists():
                prev = signed(path) if args.verify else read(path)
                check(all(prev[k] == v for k,v in pre.items()), "Changed training or selected plan")
                archive.retrieve(cache/(tag+".npz"), prev["arrays"])
            else:
                result = execute(env, f, origins, b, env_cfg["channels"][b], x, proposals)
                sig = archive.retain(cache/(tag+".npz"), dict(plans=proposals, **result), args.verify)
                seal(path, dict(**pre, arrays=sig), args.verify)
            receipts[tag] = sha(path)
            if (b+1)%8 == 0 or args.pilot:
                print("Submitted causal actuator batch", tag, flush=True)
    check(cfg == parent(args.pilot, gpu)[0], "Changed sources")
    seal(folder/"submitted.json", dict(design=stamp, batches=receipts), args.verify)


if __name__ == "__main__":
    main()
