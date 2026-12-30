"""Reconstruct causal regressions on a common sequence of real commands and observations."""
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
from analysis.mqr_jepa_contact_memory import due, validate
from analysis.mqr_jepa_delay_start import score_next
from experiments import mqr_jepa_contact_memory as exp
from mqr.jepa.neural_push import mirror, motor

BEHAVIOR = ("body", "ring", "frozen")
LAGS = (2, 4, 5)
OUT = exp.OUT/"common"
T = exp.T


def causal_fit(features: torch.Tensor, z: torch.Tensor, k: torch.Tensor,
               moved: torch.Tensor, prior) -> torch.Tensor:
    """Fit [N,T,D,5] on labels at i+k[i] <= t only. Zero length bypasses the fit.

    Group by horizon, so one prefix sum per group admits exactly the examples
    whose targets have arrived. Observations have shape [N,T+1,D]. Length -1
    marks post-termination padding and is never used in a fit.
    """
    n, steps, d, width = features.shape
    if z.shape != (n, steps+1, d) or k.shape != (n, steps) or moved.shape != k.shape:
        raise ValueError("Expected matching features, labels and horizons")
    result = z[:, :-1].clone()
    stage = torch.zeros_like(moved) if prior.mode == "shared" else moved
    for g, (a, b) in enumerate(zip(prior.gram, prior.rhs, strict=True)):
        horizon = 1 + g % 5
        mask = (k == horizon) & (stage == bool(g//5))
        if not mask.any():
            continue
        i, t = torch.where(mask)
        f = features[i, t].double()
        if prior.mode == "frozen":
            beta = torch.linalg.solve(a, b).expand(len(i), -1)
        else:
            # Form the additive moments at the observation time, not submission time.
            gram = f.new_zeros(n, steps+1, width, width+1)
            valid = t+horizon <= (k >= 0).sum(1)[i]
            r, s = i[valid], t[valid]
            end = s + horizon
            y = (z[r, end] - z[r, s]).double()
            design = f[valid]
            gram[r, end] = design.mT @ torch.cat((design, y[..., None]), -1)
            stats = gram.cumsum(1)[i, t]
            beta = torch.linalg.solve(a+stats[:, :, :-1], b[None, :, None]+stats[:, :, -1:])
        result[i, t] += (features[i, t] @ beta.reshape(-1, width, 1).to(z)).squeeze(-1)
    return result


def affine(x: torch.Tensor, u: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return x+torch.cat((x, u), -1) @ weights[:-1]+weights[-1]


def reconstruct(data: dict, side: np.ndarray, model, ref) -> tuple:
    """Use only prior scores for blind delay and the last observed response for the residual."""
    n = len(side)
    s = torch.from_numpy(side)
    x = mirror(torch.from_numpy(data["states"]).reshape(-1, 23),
               s.repeat_interleave(T+1)).view(n, T+1, 23)
    u = motor(torch.from_numpy(data["actions"]).reshape(-1, 2),
              s.repeat_interleave(T)).view(n, T, 2)
    z = model.encode(x.flatten(0, 1)).view(n, T+1, -1)
    k = torch.from_numpy(data["estimate"]).long()
    idx = torch.arange(T)[:, None] - torch.arange(6)[None]
    choices = torch.where((idx >= 0)[None, :, :, None], u[:, idx.clamp_min(0)], 0.)
    guesses = affine(x[:, :-1, None, 2:4].expand(-1, -1, 6, -1), choices, ref.velocity)
    losses = score_next(guesses.reshape(-1, 6, 2), x[:, 1:, 2:4].reshape(-1, 2)).view(n, T, 6)
    # Match the accumulating float32 score table before the next prediction.
    total = losses.new_zeros(n, 6)
    selected = []
    for j in range(T):
        use = k[:, j] >= 0
        check(torch.equal(k[use, j], total[use].argmin(1)), "Future feedback in horizon")
        total += losses[:, j]
        selected.append(total.argmin(1))
    after = torch.stack(selected, 1)
    i, t = torch.arange(n)[:, None], torch.arange(T)[None]
    last = choices[i, t, after]
    y0 = affine(x[:, :-1], last, ref.body)
    innovations = z[:, 1:]-model.encode(y0.flatten(0, 1)).view(n, T, -1)
    times = t.T - torch.arange(4, 0, -1)[None]
    window = torch.where((times >= 0)[None, :, :, None], innovations[:, times.clamp_min(0)], 0.)
    change = z[:, :-1] - z[:, (t[0]-1).clamp_min(0)]
    moved = (x[:, :-1, 4:6]-x[:, :1, 4:6]).norm(dim=-1).cummax(1).values > .001
    body, latent = x[:, :-1].clone(), z[:, :-1].clone()
    for j in range(5):
        use = k > j
        when = t-k+j
        cmd = torch.where((when >= 0)[..., None], u[i, when.clamp(0, T-1)], 0.)
        body[use] = affine(body[use], cmd[use], ref.body)
        latent[use] += model.increment(latent[use], cmd[use])
    physical = model.encode(body.flatten(0, 1)).view(n, T, -1)
    return z, k, physical, latent, change, window, moved


def metric(values: torch.Tensor, i: torch.Tensor, n: int) -> dict:
    """Report both exposure-weighted sums and equally weighted episode means."""
    counts = torch.bincount(i, minlength=n)
    weights = torch.bincount(i, weights=values.double(), minlength=n)
    return dict(n=len(i), total=float(weights.sum()), episodes=int((counts > 0).sum()),
                episode_sum=float((weights/counts.clamp_min(1)).sum()))


@torch.inference_mode()
def replay(data: dict, lag: int, behavior: str, side: np.ndarray, model, ref, priors: dict) -> dict:
    z, k, b, j, change, window, moved = reconstruct(data, side, model, ref)
    n, _, d = z.shape
    duration = torch.from_numpy(data["duration"]).long()
    time = torch.arange(T)[None]
    i, t = torch.where((k > 0) & (time+k <= duration[:, None]))
    end = t + k[i, t]
    check(len(i) == int(due(data["estimate"], data["duration"]).sum()), "Lost labels")
    r, s = torch.where(time+lag < duration[:, None])
    target_action = model.policy(z[r, s+lag], None, "jepa").action
    out = {}
    for mode in ("hold", *exp.memory.MODES):
        if mode in ("hold", "body", "jepa"):
            pred = {"hold": z[:, :-1], "body": b, "jepa": j}[mode]
        else:
            prior = priors[mode]
            f = exp.memory.design(z[:, :-1].reshape(-1, d), b.reshape(-1, d), j.reshape(-1, d),
                                  change.reshape(-1, d), window.reshape(-1, 4, d),
                                  k.flatten().clamp_min(0), prior.scale, mode)
            pred = causal_fit(f.reshape(n, T, d, -1), z, k, moved, prior)
        loss = (pred[i, t]-z[i, end]).square().mean(-1)
        action = model.policy(pred[r, s], None, "jepa").action
        err = (target_action-action).square().sum(-1)
        info = {"mature": metric(loss, i, n), "action": metric(err, r, n)}
        if behavior == mode and mode in ("ring", "frozen"):
            values = torch.zeros_like(k, dtype=loss.dtype)
            values.index_put_((i, end-1), loss, accumulate=True)
            old = torch.from_numpy(data["sse"])
            info["max_delta"] = float((values-old).abs().max())
            check(torch.allclose(values, old, rtol=1.e-5, atol=2.e-6), "Mature loss changed")
        out[mode] = info
    return out


def sources(seed: int) -> dict:
    files = (Path(__file__), ROOT/"analysis/mqr_jepa_contact_replay_protocol.md",
             ROOT/"analysis/mqr_jepa_contact_memory.py", ROOT/"analysis/mqr_jepa_delay_start.py",
             exp.OUT/f"audit-{seed}.json")
    return {**exp.sources(seed), **{str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in files}}


def record(seed: int, verify: bool) -> dict:
    arrays, meta = exp.low.starts.load(seed)
    net = exp.baseline.first.live.options.frozen(seed, "jepa")
    ref = exp.memory.Reference.fit(net, exp.low.source_data(arrays))
    priors = exp.retrieve(seed, net, ref, meta)
    audit = read(exp.OUT/f"audit-{seed}.json")
    check(audit["sources"] == exp.sources(seed), "Changed trial")
    out = {}
    for panel in exp.PANELS:
        side, _ = exp.baseline.first.committed(seed, panel, net)
        for lag, mode in product(LAGS, BEHAVIOR):
            tag = f"{seed}-{panel}-{lag}-blind"
            path = exp.OUT/f"cell-{tag}.json"
            receipt = read(path)
            check(sha256(path.read_bytes()).hexdigest() == audit["cells"][f"{panel}_{lag}_blind"]["source"]
                  and receipt["sides"] == exp.DIGEST(side), "Unmatched trace")
            archive = (exp.baseline.CACHE/f"{seed}-{panel}-{lag}-blind_body.npz" if mode == "body"
                       else exp.CACHE/f"{tag}-{mode}.npz")
            with np.load(archive, allow_pickle=False) as f:
                data = dict(f)
            check({k: exp.DIGEST(v) for k, v in data.items()} == receipt["arms"][mode]["sha256"],
                  "Changed trial")
            validate(data, lag, "blind", mode != "body")
            out[f"{panel}_{lag}_{mode}"] = replay(data, lag, mode, side, net, ref, priors)
    result = dict(seed=seed, sources=sources(seed), cells=out)
    exp.low.write(OUT/f"seed-{seed}.json", result, verify)
    print("Verified" if verify else "Replayed", seed, flush=True)
    return result


def aggregate(records: list[dict]) -> dict:
    result = {}
    for trace in BEHAVIOR:
        means = {}
        for mode in ("hold", *exp.memory.MODES):
            values = [r["cells"][f"{p}_{lag}_{trace}"][mode]
                      for r, p, lag in product(records, exp.PANELS, LAGS)]
            means[mode] = {}
            for m in ("mature", "action"):
                a = {k: sum(v[m][k] for v in values) for k in ("n", "total", "episodes", "episode_sum")}
                means[mode][m] = dict(n=a["n"], episodes=a["episodes"], by_step=a["total"]/a["n"],
                                      by_episode=a["episode_sum"]/a["episodes"])
        result[trace] = means
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, choices=exp.SEEDS, default=exp.SEEDS)
    args = p.parse_args()
    torch.set_num_threads(1)
    records = [record(seed, args.verify) for seed in args.seeds]
    if tuple(args.seeds) == tuple(exp.SEEDS):
        result = dict(scope="common_observed_trajectories_not_control", tables=aggregate(records),
                      seeds={str(r["seed"]): aggregate([r]) for r in records},
                      source={str(s): sha256((OUT/f"seed-{s}.json").read_bytes()).hexdigest()
                              for s in exp.SEEDS})
        exp.low.write(OUT/"summary.json", result, args.verify)
