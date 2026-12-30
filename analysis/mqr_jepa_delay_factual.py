"""Use physically applied actions for transition MSE, and a common trace for arrival forecasts."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_delay_start import command_queue, active, validate_arrays
from experiments import mqr_jepa_delay_start as exp
from mqr.jepa.neural_push import mirror, motor

OUT = exp.OUT/"factual"
ARRIVAL = ("hold", "drift", "full", "warm", "blind", "reverse", "mean", "last", "zero", "ridge", "body")


def sample(d: dict, side: np.ndarray) -> tuple:
    i, t = np.where(active(d["duration"]))
    signs = torch.from_numpy(side[i])
    local = [mirror(torch.from_numpy(d["states"][i, t+j]), signs) for j in (0, 1)]
    moves = motor(torch.from_numpy(d["applied"][i, t]), signs)
    return i, t, local[0], local[1], moves


def parts(t: np.ndarray, lag: int) -> dict[str, np.ndarray]:
    return {"start": t < lag, "moving": t >= lag}


def one_step(d: dict, side: np.ndarray, model, lag: int) -> dict:
    i, t, x, y, applied = sample(d, side)
    z = model.encode(x)
    target = model.encode(y)
    delay_guess = d["estimate"][i, t]
    j = t - delay_guess
    u = d["actions"][i, j.clip(min=0)].copy()
    u[j < 0] = 0.
    chosen = motor(torch.from_numpy(u), torch.from_numpy(side[i]))
    equal = (chosen == applied).all(1).numpy()

    def evaluate(action: torch.Tensor) -> np.ndarray:
        return (target - (z + model.increment(z, action))).square().mean(1).numpy()

    theory = evaluate(chosen)
    fact = evaluate(applied)
    record = d["error"][i, t]
    check(np.allclose(record, theory, atol=2.e-7, rtol=1.e-5), "Recorded hypothesis not reproducible")
    check(np.array_equal(theory[equal], fact[equal]), "Same command has inconsistent forecasts")
    return {k: {"n": int(mask.sum()), "different": int((~equal & mask).sum()),
                "forecast_sse": float(theory[mask].sum(dtype=np.float64)),
                "applied_sse": float(fact[mask].sum(dtype=np.float64))}
            for k, mask in parts(t, lag).items()}


def arrive(x: torch.Tensor, prev: torch.Tensor, queue: torch.Tensor, length: torch.Tensor,
           mode: str, model, ref) -> torch.Tensor:
    z = model.encode(x)
    if mode == "hold":
        return z
    if mode == "drift":
        return z+length[:, None]*(z-model.encode(prev))
    value = x if mode == "body" else z
    for step in range(int(length.max())):
        action = queue[:, step]
        if mode in ("body", "ridge"):
            weights = ref.body if mode == "body" else ref.latent
            next_x = value + torch.cat((value, action), 1) @ weights[:-1] + weights[-1]
        else:
            next_x = value + model.increment(value, action)
        value = torch.where(length[:, None] > step, next_x, value)
    return model.encode(value) if mode == "body" else value


def arrival(d: dict, side: np.ndarray, model, ref, lag: int) -> dict:
    i, t = np.where(active(d["duration"]) &
                    (np.arange(exp.T)[None]+lag <= d["duration"][:, None]))
    signs = torch.from_numpy(side[i])
    x = mirror(torch.from_numpy(d["states"][i, t]), signs)
    pre = mirror(torch.from_numpy(d["states"][i, np.maximum(t-1, 0)]), signs)
    # At most five historical commands. Exclude the current command and all later ones.
    index = t[:, None]-np.arange(5, 0, -1)
    history = d["actions"][i[:, None], index.clip(min=0)].copy()
    history[index < 0] = 0.
    commands = torch.from_numpy(history)
    commands[:, :, 1] *= signs[:, None]
    chosen = torch.as_tensor(d["estimate"][i, t], dtype=torch.long)
    future = {}
    for mode in ARRIVAL:
        if mode == "full":
            length = torch.full_like(chosen, lag)
        elif mode == "warm":
            length = torch.as_tensor(np.minimum(t, lag))
        else:
            length = chosen
        queue = command_queue(commands, length, 5, mode)
        future[mode] = arrive(x, pre, queue, length, mode, model, ref)
    truth = model.encode(mirror(torch.from_numpy(d["states"][i, t+lag]), signs))
    check(torch.equal(future["warm"][t >= lag], future["full"][t >= lag]), "Late startup discrepancy")
    errors = {mode: (yh-truth).double().square().mean(1).numpy() for mode, yh in future.items()}
    return {key: dict(n=int(mask.sum()), sse={m: float(v[mask].sum()) for m, v in errors.items()})
            for key, mask in parts(t, lag).items()}


def sources(seed: int) -> dict:
    paths = (ROOT/"analysis/mqr_jepa_delay_factual_protocol.md", Path(__file__),
             ROOT/"analysis/mqr_jepa_delay_start.py", exp.OUT/f"audit-{seed}.json")
    return {**exp.sources(seed), **{str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths}}


@torch.inference_mode()
def record(seed: int, verify: bool) -> dict:
    archived = read(exp.OUT/f"audit-{seed}.json")
    arrays, _ = exp.first.low.starts.load(seed)
    model = exp.first.live.options.frozen(seed, "jepa")
    ref = exp.policy.Reference.fit(model, exp.first.low.source_data(arrays))
    results = {}
    for panel in exp.BLOCKS:
        side, _ = exp.first.committed(seed, panel, model)
        for lag in exp.LAGS:
            key = f"{panel}_{lag}"
            path = exp.OUT/f"cell-{seed}-{panel}-{lag}.json"
            check(archived["cells"][key]["receipt"] == sha256(path.read_bytes()).hexdigest(),
                  "Unverified physical results")
            info = read(path)
            check(info["sources"] == exp.sources(seed) and model.fingerprint() == info["model"],
                  "Different controller")
            transitions = {}
            for mode in exp.policy.ARMS:
                with np.load(exp.CACHE/f"{seed}-{panel}-{lag}-{mode}.npz", allow_pickle=False) as f:
                    data = dict(f)
                check({k: exp.digest(v) for k, v in data.items()} == info["arms"][mode]["sha256"],
                      "Unexpected physical trial")
                validate_arrays(data, lag)
                transitions[mode] = one_step(data, side, model, lag)
                if mode == "blind_jepa":
                    forecasts = arrival(data, side, model, ref, lag)
            results[key] = {"one_step": transitions, "arrival": forecasts}
        print("FACTUAL", seed, panel, flush=True)
    result = dict(sources=sources(seed), seed=seed, cells=results)
    exp.first.low.write(OUT/f"seed-{seed}.json", result, verify)
    return result


def aggregate() -> dict:
    output, digests = {}, {}
    rows = []
    for seed in exp.SEEDS:
        f = OUT/f"seed-{seed}.json"
        data = read(f)
        check(data["sources"] == sources(seed) and seed == data["seed"], "Stale seed")
        digests[str(seed)] = sha256(f.read_bytes()).hexdigest()
        rows.append(data["cells"])
    for key, lags in [*((str(lag), [lag]) for lag in exp.LAGS), ("new", [2, 4])]:
        group = [d[f"{p}_{lag}"] for d in rows for p in exp.BLOCKS for lag in lags]
        output[key] = {}
        for stage in ("start", "moving", "all"):
            segments = [stage] if stage != "all" else ["start", "moving"]
            table = {}
            for mode in exp.policy.ARMS:
                values = [r["one_step"][mode][k] for r in group for k in segments]
                count = sum(v["n"] for v in values)
                table[mode] = {m: sum(v[m] for v in values) for m in ("n", "different")}
                for metric in ("forecast", "applied"):
                    table[mode][metric] = sum(v[metric+"_sse"] for v in values)/count if count else None
            tests = [r["arrival"][k] for r in group for k in segments]
            n = sum(v["n"] for v in tests)
            ss = {m: sum(v["sse"][m] for v in tests) for m in ARRIVAL}
            arrival_table = {m: {"mse": s/n if n else None,
                                 "relative": s/ss["hold"] if ss["hold"] else None} for m, s in ss.items()}
            output[key][stage] = dict(n_arrival=n, trace="blind_jepa", arrival=arrival_table, one_step=table)
    check(sum(v["n"] for lag in exp.LAGS for v in output[str(lag)]["all"]["one_step"].values()) ==
          sum(v["steps"] for lag in exp.LAGS for v in
              read(exp.OUT/"summary.json")["panels"][f"pooled_{lag}"]["arms"].values()), "Lost actual transitions")
    return dict(scope="offline_innovation_and_arrival_diagnostic", source_files=digests, by_delay=output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--seeds", type=int, nargs="+", choices=exp.SEEDS)
    group.add_argument("--summary", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.summary:
        out = aggregate()
        exp.first.low.write(OUT/"summary.json", out, args.verify)
        print(out["by_delay"]["new"]["all"]["arrival"])
    else:
        for s in args.seeds:
            record(s, args.verify)
