"""Source-only actor-sensitive calibration and causal replay on known development batches."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_features import spectrum
from experiments import mqr_jepa_arrival_memory as prior
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc
from mqr.jepa import actor_metric, arrival_memory as memory

MODES = tuple(m for m in memory.MODES if m not in ("frozen", "hold"))
ARMS = ("frozen", "visual_ring", "visual_scale", "motor_ring", "motor_scale", "early_ring",
        *("joint_"+m for m in MODES))
PROTOCOL = ROOT/"analysis/mqr_jepa_actor_metric_protocol.md"
CACHE = enc.HOME/"cache/pusht-actor-metric"
OUTPUT = frames.OUT/"actor_metric.json"
DEVICE = "cuda:0"


def version() -> dict:
    return dict(script=e1.sha256_file(Path(__file__)), protocol=e1.sha256_file(PROTOCOL),
                function=e1.sha256_file(Path(actor_metric.__file__)), prior=e1.sha256_file(prior.OUTPUT),
                measurement=e1.sha256_file(prior.REPORT))


def readout_name(name: str, k: int) -> tuple[str, str] | None:
    if name == "frozen" or (name == "early_ring" and k > 2):
        return None
    metric, method = name.split("_", 1)
    return ("joint" if metric == "early" else metric), method


def predict(prefix: memory.Path, directions: dict, params: dict, k: int) -> torch.Tensor:
    """All arms have the same nominal context. No availability or stop masks."""
    forecasts = []
    for arm in ARMS:
        name = readout_name(arm, k)
        if name is None or params[name] is None:
            forecasts.append(prefix.endpoint)
        else:
            forecasts.append(memory.apply_readout(prefix.endpoint, directions[name[1]], params[name]))
    return torch.stack(forecasts)


class Fits:
    """Multi-criterion streaming readouts. The estimates never share weights across checkpoints."""

    def __init__(self):
        self.stats = {(j, k, m): actor_metric.ActorMetric() for j in range(2)
                      for k in range(1, 6) for m in MODES}
        self.autograd = dict(rows=0, forwards=0, backward=0)

    def params(self, j: int, k: int) -> dict:
        return {(q, m): self.stats[j, k, m].coefficients(q)
                for m in MODES for q in (("joint", "visual", "motor") if m in ("ring", "scale")
                                         else ("joint",))}

    def state(self) -> dict:
        result = {}
        for j in range(2):
            for k in range(1, 6):
                params = self.params(j, k)
                for m in MODES:
                    fit = self.stats[j, k, m]
                    coefs = {q: (value.tolist() if value is not None else None)
                             for (q, method), value in params.items() if method == m}
                    arrays = [item for h in (fit.visual, fit.motor) for item in (h.gram, h.rhs)]
                    arrays += [fit.visual_energy, fit.motor_energy]
                    result[f"{j}_{k}_{m}"] = dict(n=fit.visual.count, live=fit.motor.count, bytes=fit.nbytes,
                                                  coef=coefs, stats=[digest(v.cpu().numpy()) for v in arrays
                                                                    if v is not None])
        return dict(fits=result, autograd=dict(self.autograd))

    def forecast(self, start: torch.Tensor, path: torch.Tensor, u: torch.Tensor,
                 slots: torch.Tensor) -> dict:
        n = len(start)-len(slots)
        first = memory.Path(start[:n], path[:n], u[:n])
        retained = {m: memory.Prior.store(first, m).select(slots) for m in MODES}
        batch = {}
        for j, s in enumerate((slice(n), slice(n, None))):
            if j and not len(slots):
                continue
            for k in range(1, 6):
                prefix = memory.Path(start[s], path[s, :k], u[s, :k])
                x = {m: memory.directions(prefix, m, retained[m] if j else None) for m in MODES}
                batch[j, k] = (predict(prefix, x, self.params(j, k), k), x)
        return batch

    def update(self, j: int, k: int, x: dict, valid: torch.Tensor, eligible: torch.Tensor,
               baseline: torch.Tensor, goal: torch.Tensor, u: torch.Tensor, actual: torch.Tensor,
               model) -> None:
        """Source batch only, after the full forecast and when outcomes become available."""
        check(not (eligible & ~valid).any() and (k < 5 or not eligible.any()), "Invalid motor targets")
        if not valid.any():
            return
        jac, error = None, None
        if eligible.any():
            prev = model.action_encoder(u[eligible, None])[:, -1]
            target = goal[eligible]

            def policy(z):
                return model.intent_actor.action_mean(z, model.goal_intent(z, target, 5-k), prev)

            ref, jac = actor_metric.sensitivity(policy, baseline[eligible])
            error = policy(actual[eligible])-ref
            self.autograd["rows"] += len(error)
            self.autograd["forwards"] += 2
            self.autograd["backward"] += error.shape[1]
        delta = (actual-baseline)[valid]
        for m in MODES:
            self.stats[j, k, m].observe(x[m][valid], delta, eligible[valid], jac, error)


def compare_prior(key: str, report: dict, values: dict) -> float:
    """Reconstruct the original visual-only control independently of its forecasts."""
    with np.load(prior.CACHE/(key+".npz"), allow_pickle=False) as file:
        old = {s: file[s] for s in ("forecast", "live", "index", "k")}
    check(all(digest(v) == report["arrays"][s] for s, v in old.items()), "Different reference predictions")
    check(all(np.array_equal(old[s], values[s]) for s in ("live", "index", "k")), "Different cohort")
    error = 0.
    for m in ("frozen", "ring", "scale"):
        arm = m if m == "frozen" else "visual_"+m
        ref = old["forecast"][:, prior.METHODS.index(m)]
        error = max(error, float(np.abs(ref-values["forecast"][:, ARMS.index(arm)]).max()))
    check(error < 5.e-6, "Visual estimator changed")
    return error


@torch.no_grad()
def cell(data: dict, steps: np.ndarray, model, fits: Fits, training: bool,
         device: str = DEVICE) -> tuple[dict, dict]:
    n = len(steps)
    start, p, u = (torch.as_tensor(data[name], device=device) for name in ("start", "path", "commands"))
    slots = torch.as_tensor(data["slots"][n:], device=device)
    batch = fits.forecast(start, p, u, slots)
    reached, live = prior.masks(steps, data["plan"], data["slots"])
    check(np.array_equal(reached, data["valid"]), "Wrong measurements")
    observed, goal = (torch.as_tensor(data[name], device=device) for name in ("observed", "goal"))
    results, ranks = {}, {}
    discrepancy = 0.
    for (j, k), (z, x) in batch.items():
        select = np.flatnonzero(data["plan"] == j)
        mask = reached[select, k-1]
        true, target, last = observed[select, k-1], goal[select], u[select, k-1]
        action = prior.actor(model, torch.cat((z, true[None])), target, last, k)
        if k < 5:
            discrepancy = max(discrepancy, float((action[0]-u[select, k]).abs().max()))
            check(discrepancy < 1.e-4, "Frozen actor could not reproduce an issued plan")
        if not mask.any():
            continue
        indices = select[mask]
        predict_z = z.cpu().numpy()[:, mask]
        predict_a = action.cpu().numpy()[:, mask]
        measured = true.cpu().numpy()[mask]
        if k == 5:
            ranks[str(j)] = {a: spectrum(v) for a, v in zip((*ARMS, "observed"), (*predict_z, measured),
                                                           strict=True)}
        fields = dict(index=indices, source=data["sources"][indices], plan=data["plan"][indices],
                      k=np.full(len(indices), k, dtype=np.int8), live=live[indices, k-1],
                      contact=data["contact"][indices, :k].sum(1) > 0,
                      forecast=predict_z.transpose(1, 0, 2), action=predict_a.transpose(1, 0, 2),
                      z_mse=np.square(predict_z.astype(np.float64)-measured).mean(2).T,
                      a_mse=np.square(predict_a[:-1].astype(np.float64)-predict_a[-1]).mean(2).T,
                      top1=prior.top1(predict_z, measured).T)
        for name, value in fields.items():
            results.setdefault(name, []).append(value)
        if training:
            available = torch.as_tensor(mask, device=device)
            eligible = torch.as_tensor(live[select, k-1] & (k < 5), device=device)
            fits.update(j, k, x, available, eligible, z[0], target, last, true, model)
    results = {key: np.concatenate(v) for key, v in results.items()}
    check(all(np.isfinite(v).all() for v in results.values()) and len(results["index"]) == reached.sum(),
          "Incomplete batch")
    return results, dict(max_action_error=discrepancy, count=int(reached.sum()), ranks=ranks)


def aggregate(records: dict) -> dict:
    result = {}
    for panel in frames.PANELS:
        by_weight = {}
        for w in TRAIN:
            rows = {}
            for key, record in records.items():
                if record["panel"] != panel or record["weight"] != w:
                    continue
                with np.load(CACHE/(key+".npz"), allow_pickle=False) as f:
                    for s in ("plan", "live", "k", "contact", "z_mse", "a_mse", "top1"):
                        item = f[s]
                        check(digest(item) == record["arrays"][s], "Changed score")
                        rows.setdefault(s, []).append(item)
            a = {s: np.concatenate(v) for s, v in rows.items()}
            second = a["plan"] == 1
            endpoint = second & (a["k"] == 5)
            active = second & (a["k"] < 5) & a["live"]
            groups = dict(endpoint=endpoint, next_action=active)
            for k in range(1, 5):
                groups[f"block_{k}"] = active & (a["k"] == k)
            for name, mask in (("endpoint", endpoint), ("next_action", active)):
                groups[name+"_contact"] = mask & a["contact"]
                groups[name+"_free"] = mask & ~a["contact"]
            checkpoint = {}
            for group, mask in groups.items():
                item = dict(n=int(mask.sum()))
                if mask.any():
                    for metric in ("z_mse", "a_mse", "top1"):
                        item[metric] = dict(zip(ARMS, a[metric][mask].mean(0).tolist(), strict=True))
                checkpoint[group] = item
            by_weight[str(w)] = checkpoint
        macro = {}
        for group in by_weight["0"]:
            if all(r[group]["n"] for r in by_weight.values()):
                macro[group] = {s: {m: float(np.mean([r[group][s][m] for r in by_weight.values()]))
                                    for m in ARMS} for s in ("z_mse", "a_mse", "top1")}
        z, a = macro["endpoint"]["z_mse"], macro["next_action"]["a_mse"]
        result[panel] = dict(macro=macro, checkpoints=by_weight,
                             improve_both=z["joint_ring"] < z["frozen"] and a["joint_ring"] < a["frozen"])
    return result


def run(verify: bool) -> None:
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    gpu = e1.bind_gpu()
    metadata, source = prior.inputs()
    original = read(prior.OUTPUT)
    check(source == original["inputs"] and original["gpu"] == gpu and
          read(prior.REPORT)["parent"] == e1.sha256_file(prior.OUTPUT), "Unverified first stage")
    cfg = version()
    CACHE.mkdir(parents=True, exist_ok=True)
    records, weights = {}, {}
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            checkpoint = e1.checkpoint(enc.HOME, "pusht", w)
            expected = e1.sha256_file(enc.HOME/"checkpoints"/checkpoint)
            model = swm.wm.utils.load_pretrained(checkpoint).requires_grad_(False).eval().to(DEVICE)
            fits = Fits()
            history = {}
            for label in frames.PANELS:
                for key, meta in sorted(metadata.items(), key=lambda r: r[1]["draw"]):
                    if meta["weight"] != w or meta["panel"] != label:
                        continue
                    check(meta["checkpoint"] == expected, "Different weights")
                    data = enc.load(key, meta)
                    row = read(frames.DEV/frames.PANELS[label][0]/f"{key}-identity.json")
                    values, item = cell(data, np.array(row["trace"]["live_steps"]), model, fits, label == "source")
                    error = compare_prior(key, original["panels"][key], values)
                    hashes = {k: digest(v) for k, v in values.items()}
                    path = CACHE/(key+".npz")
                    if verify or path.exists():
                        with np.load(path, allow_pickle=False) as f:
                            check(hashes == {k: digest(f[k]) for k in f.files}, "Different predictions")
                    else:
                        with path.open("xb") as handle:
                            np.savez_compressed(handle, **values)
                    records[key] = dict(**item, arrays=hashes, replay_error=error, weight=w,
                                        panel=label, draw=meta["draw"])
                    if label == "source":
                        history[key] = fits.state()
                    print("Metric", key, item["count"], flush=True)
                state = fits.state()
                if label == "source":
                    weights[str(w)] = dict(history=history, frozen=state)
                check(state == weights[str(w)]["frozen"], "Unexpected adaptation after support")
            del model, fits
            gc.collect()
            torch.cuda.empty_cache()
    check(len(records) == 54 and cfg == version() and source == prior.inputs()[1], "Incomplete panel")
    result = dict(scope="development_known_trajectory_frozen_actor", gpu=gpu, setup=cfg, arms=list(ARMS),
                  weights=weights, panels=records, diagnostics=aggregate(records))
    frames.save(OUTPUT, result, verify)
    print("Checked all", len(records), sum(r["count"] for r in records.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.verify)
