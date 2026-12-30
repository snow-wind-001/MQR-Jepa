"""Rebuild queue and action-delay evidence from saved physical transitions.

Only unpadded states and actually issued commands are inspected. Reconstruct
one-step forecasts from saved history independently of the live observer.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_neural_delay as exp
from mqr.jepa.neural_push import mirror, motor

CONTROLS = exp.observer.CONTROLS
T = exp.low.STEPS
BATCH = exp.low.BATCH
HYPOTHESES = exp.observer.MAX_DELAY+1
TESTS = (("ring", "direct"), ("known", "known_sham"), ("ring", "sham"),
         ("ring", "identify_only"), ("ring", "velocity"), ("ring", "ridge_velocity"),
         ("ring", "ridge_latent"), ("ring", "ridge_rollout"), ("ring", "ridge_both"),
         ("known", "known_ridge"), ("ring", "fifo"), ("ring", "reverse"),
         ("ring", "mean"), ("ring", "last"), ("ring", "zero"))


def active(n: np.ndarray) -> np.ndarray:
    return np.arange(T) < n[:, None]


def validate_arrays(d: dict, lag: int) -> None:
    """Check censoring and reconstruct actual commands by slicing, without queues."""
    n = d["duration"]
    mask = active(n)
    check(len(n) == 96 and np.all((n >= 1) & (n <= T)) and
          not np.any(d["wall"] & d["success"]) and np.all((n == T) | d["wall"] | d["success"]),
          "Missing final status")
    check(all(np.isfinite(v).all() for v in d.values()), "Nonfinite trace")
    states = d["states"]
    check(states.shape == (len(n), T+1, 23), "Bad shape")
    valid = np.arange(T+1) <= n[:, None]
    exp.low.policy.assert_neutral(states[valid])
    check(not np.any(states[~valid]) and not np.any(d["actions"][~mask]) and
          not np.any(d["applied"][~mask]) and np.all(d["error"][~mask] == -1.) and
          np.all(d["estimate"][~mask] == -1), "Padding entered trajectory")
    check(np.all(d["error"][mask] >= 0.) and np.isin(d["estimate"][mask], np.arange(HYPOTHESES)).all()
          and np.square(d["actions"]).sum(-1).max() < 1.00001, "Illegal action or score")
    issued = d["actions"]
    sent = np.zeros_like(issued)
    sent[:, lag:] = issued[:, :T-lag]
    check(sent[mask].tobytes() == d["applied"][mask].tobytes(), "Delay queue mismatch")


def affine(w: torch.Tensor, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return x + torch.cat([x, u], -1) @ w[:-1] + w[-1]


@torch.inference_mode()
def replay(d: dict, side: np.ndarray, model, source, lag: int, name: str, cost: dict) -> float:
    """Independent causal evidence via historical world commands, including lag zero."""
    cfg = CONTROLS[name]
    n = d["duration"]
    calls, rows, batches, max_error = 0, 0, 0, 0.
    for start in range(0, len(n), BATCH):
        ix = np.arange(start, min(start+BATCH, len(n)))
        width = len(ix)
        signs = torch.ones(BATCH)
        signs[:width] = torch.from_numpy(side[ix])
        score = torch.zeros(BATCH, HYPOTHESES)
        for t in range(int(n[ix].max())):
            use = np.flatnonzero(n[ix] > t)
            used = ix[use]
            if cfg.evidence in ("fixed", "known"):
                expected = torch.full((BATCH,), lag if cfg.evidence == "known" else 0)
            else:
                expected = torch.argmin(score, 1)
            check(np.array_equal(expected[use].numpy(), d["estimate"][used, t]), "Post-update estimate leaked")
            x, y = torch.zeros(BATCH, 23), torch.zeros(BATCH, 23)
            x[use] = torch.from_numpy(d["states"][used, t])
            y[use] = torch.from_numpy(d["states"][used, t+1])
            x, y = mirror(x, signs), mirror(y, signs)
            z, truth = model.encode(x), model.encode(y)
            h = 1 if name == "direct" else HYPOTHESES
            u = torch.zeros(BATCH, h, 2)
            for j in range(min(h, t+1)):
                u[use, j] = motor(torch.from_numpy(d["actions"][used, t-j]), signs[use])
            repeated = z[:, None].expand(-1, h, -1)
            inc = model.forward_model(torch.cat([repeated, u], -1).reshape(BATCH*h, -1))
            prediction = repeated + inc.reshape(BATCH, h, -1)
            one = z + model.forward_model(torch.cat((z, u[:, 0]), -1))
            prediction[expected == 0, 0] = one[expected == 0]
            err = (prediction[use, expected[use]] - truth[use]).square().mean(1).numpy()
            delta = np.abs(err - d["error"][used, t])
            max_error = max(max_error, float(delta.max()))
            check(np.allclose(err, d["error"][used, t], rtol=1.e-5, atol=1.e-7), "Incorrect prior forecast")
            more = int(expected[use].max()) if cfg.extrapolate in ("sham", "jepa") else 0
            calls += 2 + int(h>1) + more
            rows += BATCH*(2 + (h if h>1 else 0) + more)
            batches += 1
            if cfg.evidence in ("known", "fixed"):
                continue
            if cfg.evidence == "velocity":
                prediction = torch.nn.functional.normalize(u, dim=-1)
                truth = torch.nn.functional.normalize(y[:, 2:4]-x[:, 2:4], dim=-1)
            elif cfg.evidence == "ridge_velocity":
                prediction = affine(source.velocity, x[:, None, 2:4].expand(-1, h, -1), u)
                truth = y[:, 2:4]
            elif cfg.evidence == "ridge_latent":
                prediction = affine(source.latent, repeated, u)
            diff = (prediction-truth[:, None]).square().sum(-1)
            spread = (prediction - prediction.mean(1, keepdim=True)).square().sum(-1).mean(1)
            valid = use[spread[use].numpy() > 1.e-8]
            residual = diff - diff.amin(1, keepdim=True)
            score[valid] += (residual[valid] / spread[valid, None]).clamp(0., 1.)
    # Active-row replay skips finished and padded slots, whose estimates may
    # still force the fixed-width batch to perform additional masked passes.
    extra = cost["predictor_calls"] - calls
    check(batches == cost["batches"] and 0 <= extra <= 5*batches
          and (not extra or cfg.extrapolate in ("sham", "jepa"))
          and rows + BATCH*extra == cost["predictor_rows"], "Coverage or model calls changed")
    return max_error


def changed(x: dict, y: dict) -> np.ndarray:
    """Which actually shared prefixes contain a different sent command?"""
    common = np.minimum(x["duration"], y["duration"])
    return np.any((x["actions"] != y["actions"]).any(-1) & active(common), axis=1)


def compare(x: dict, y: dict) -> dict:
    hit, ref = x["success"], y["success"]
    change = changed(x, y)
    check(not ((hit != ref) & ~change).any(), "Changed score on equal controls")
    return {"net": int(hit.sum()-ref.sum()), "rescued": int((hit & ~ref).sum()),
            "harmed": int((ref & ~hit).sum()), "changed_issued": int(change.sum()),
            "changed_applied": int(changed(dict(x, actions=x["applied"]), dict(y, actions=y["applied"])).sum())}


def metrics(d: dict, lag: int) -> dict:
    alive = active(d["duration"])
    match = (d["estimate"] == lag) & alive
    any_match = match.any(1)
    counts = np.bincount(match[any_match].argmax(1), minlength=T)
    result = {"steps": int(alive.sum()), "correct": int(match.sum()), "never": int((~any_match).sum()),
              "first": counts.tolist(), "error": float(np.sum(d["error"][alive], dtype=np.float64)),
              "success": int(d["success"].sum()), "wall": int(d["wall"].sum()),
              "contact": int(d["contact"].sum()), "n": len(alive)}
    for t in (5, 10):
        result[f"correct_{t}"] = int(match[:, t].sum())
        result[f"alive_{t}"] = int(alive[:, t].sum())
    return result


def record(seed: int, *, verify: bool) -> dict:
    before = exp.sources(seed)
    arrays, meta = exp.low.starts.load(seed)
    model = exp.live.options.frozen(seed, "jepa")
    source = exp.observer.SourceTransition.fit(model, exp.low.source_data(arrays))
    items = {}
    for panel in exp.BLOCKS:
        side, block = exp.committed(seed, panel, model)
        anchor = None
        for lag in exp.LAGS:
            path = exp.OUT/f"cell-{seed}-{panel}-{lag}.json"
            receipts = read(path)
            check(receipts["seed"] == seed and receipts["sources"] == before and
                  receipts["model"] == model.fingerprint() and receipts["label"] == panel and
                  receipts["starts"] == meta["sha256"] and receipts["side_sha256"] == exp.digest(side)
                  and receipts["delay"] == lag and receipts["n"] == len(side)
                  and receipts["stage"] == block["block"] and set(receipts["results"]) == set(CONTROLS)
                  and receipts["source_sha256"] == {k: exp.digest(v.numpy()) for k, v in vars(source).items()},
                  "Stale delay result")
            data, arms = {}, {}
            for mode, cfg in CONTROLS.items():
                ref = receipts["results"][mode]
                with np.load(exp.CACHE/f"{seed}-{panel}-{lag}-{mode}.npz", allow_pickle=False) as f:
                    d = dict(f)
                check(ref["sha256"] == {k: exp.digest(v) for k, v in d.items()}, "Changed raw trajectory")
                validate_arrays(d, lag)
                if anchor is None:
                    anchor = d
                    exp.compare_live(seed, panel, anchor, block)
                check(np.array_equal(d["states"][:, 0], anchor["states"][:, 0]), "Changed starting state")
                if cfg.evidence != "known" or lag == 0:
                    check(np.array_equal(d["actions"][:, 0], anchor["actions"][:, 0]), "Delay label leak")
                if mode == "fifo":
                    check(ref == receipts["results"]["ring"], "FIFO/ring mismatch")
                if mode in ("known", "known_sham", "known_ridge") and lag == 0:
                    check(all(np.array_equal(d[k], anchor[k]) for k in d), "Unchanged zero-lag expected")
                if mode == "identify_only":
                    check(not np.any(changed(d, data["direct"])) or lag != 0 or
                          np.any(d["estimate"][active(d["duration"])] > 0), "Action changed without new evidence")
                delta = replay(d, side, model, source, lag, mode, ref["cost"])
                row = metrics(d, lag)
                check(row["steps"] == ref["steps"] and row["success"] == ref["successes"]
                      and row["wall"] == ref["walls"], "Trajectory metrics changed")
                arms[mode] = dict(row, max_error=delta, **ref["cost"])
                data[mode] = d
            pairs = {a+"-"+b: compare(data[a], data[b]) for a, b in TESTS}
            items[f"{panel}_{lag}"] = dict(receipt=sha256(path.read_bytes()).hexdigest(), arms=arms, pairs=pairs)
            print("REPLAY", seed, panel, lag, len(arms), flush=True)
    result = dict(seed=seed, sources=before, auditor=sha256(Path(__file__).read_bytes()).hexdigest(), cells=items)
    exp.low.write(exp.OUT/f"audit-{seed}.json", result, verify)
    return result


def tally(rows: list[dict]) -> dict:
    sums = {k: sum(r[k] for r in rows) for k in rows[0] if k not in ("first", "max_error")}
    if "first" in rows[0]:
        counts = np.sum([r["first"] for r in rows], 0)
        sums.update(first=counts.tolist(), max_error=max(r["max_error"] for r in rows),
                    accuracy=sums["correct"]/sums["steps"], mse=sums["error"]/sums["steps"],
                    first_median=(float(np.median(np.repeat(np.arange(T), counts))) if counts.sum() else None))
    return sums


def effects(rows: list[list[dict]]) -> dict:
    """Exact paired flips on developed networks, not individual interventions."""
    flips = np.asarray(list(product((-1, 1), repeat=len(rows))))
    cells = [r for group in rows for r in group]
    out = {}
    for a, b in TESTS:
        k = a+"-"+b
        d = np.array([sum(v["pairs"][k]["net"] for v in group) for group in rows])
        total = tally([v["pairs"][k] for v in cells])
        check(total["net"] == total["rescued"] - total["harmed"] == d.sum(), "Unpaired effect")
        n = sum(v["arms"][a]["n"] for v in cells)
        out[k] = dict(total, per_seed=d.tolist(), n=n, delta=total["net"]/n,
                      p_two=float((np.abs(flips @ d) >= abs(d.sum())).mean()))
    return out


def aggregate() -> dict:
    seeds = {}
    for seed in exp.SEEDS:
        row = read(exp.OUT/f"audit-{seed}.json")
        check(row["seed"] == seed and row["auditor"] == sha256(Path(__file__).read_bytes()).hexdigest()
              and row["sources"] == exp.sources(seed), "Unverified seed")
        for panel, lag in product(exp.BLOCKS, exp.LAGS):
            path = exp.OUT/f"cell-{seed}-{panel}-{lag}.json"
            check(row["cells"][f"{panel}_{lag}"]["receipt"] == sha256(path.read_bytes()).hexdigest(),
                  "Results changed after audit")
        seeds[seed] = row["cells"]
    columns, contrasts = {}, {}
    family = []
    for panel in exp.BLOCKS:
        for label, delays in [*((str(q), [q]) for q in exp.LAGS), ("delayed", [1, 3, 5])]:
            name = panel+"_"+label
            rows = [[cells[f"{panel}_{lag}"] for lag in delays] for cells in seeds.values()]
            columns[name] = {m: tally([v["arms"][m] for group in rows for v in group]) for m in CONTROLS}
            contrasts[name] = effects(rows)
            if label in ("delayed", "0"):
                family.extend(contrasts[name].values())
    adj = 0.
    for i, row in enumerate(sorted(family, key=lambda r: r["p_two"])):
        adj = max(adj, min(1., row["p_two"]*(len(family)-i)))
        row["p_holm"] = adj
    return dict(scope="local_neural_state_simulated_actuation_delay_development", seeds=list(seeds),
                max_delay=HYPOTHESES-1, arms=columns, effects=contrasts,
                corrected_family="15 contrasts per panel for zero and pooled 1/3/5 latency",
                audit_files={str(s): sha256((exp.OUT/f"audit-{s}.json").read_bytes()).hexdigest() for s in seeds})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--seeds", type=int, nargs="+", choices=exp.SEEDS)
    group.add_argument("--summary", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.seeds:
        for s in args.seeds:
            record(s, verify=args.verify)
    else:
        data = aggregate()
        exp.low.write(exp.OUT/"summary.json", data, args.verify)
        for name, arms in data["arms"].items():
            print(name, {m: v["success"] for m, v in arms.items()})
