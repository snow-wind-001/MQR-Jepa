"""Test a signed motor constraint on the frozen JEPA latent readout."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_features import spectrum
from experiments import mqr_jepa_motion_rotation as spin
from experiments import mqr_jepa_signed_control as signed
from mqr.jepa import arrival_control as control, arrival_memory as memory, motion_channel as channel
from mqr.jepa.arrival_memory import Path as Imagined

metric, prior, motion, e1, frames, enc = spin.metric, spin.prior, spin.motion, spin.e1, spin.frames, spin.enc
NAMES = tuple(channel.POLICIES)
PROTOCOL = ROOT/"analysis/mqr_jepa_motion_channel_protocol.md"
OUTPUT = frames.OUT/"motion_channel.json"
CACHE = enc.HOME/"cache/pusht-motion-channel"


def versions() -> dict:
    files = (Path(__file__), PROTOCOL, Path(channel.__file__), Path(control.__file__), Path(spin.__file__),
             Path(spin.translation.__file__), Path(signed.__file__), signed.regression.OUTPUT, motion.OUTPUT,
             metric.OUTPUT, spin.OUTPUT, ROOT/"test_mqr_jepa_motion_channel.py")
    return {str(p.resolve().relative_to(ROOT)): e1.sha256_file(p) for p in files}


def fit_channels(inputs: dict, w: int, reference: dict) -> tuple[dict, dict]:
    """Rebuild signed motion statistics from measured support transitions only."""
    estimator = memory.CommandFit(.01)
    for key, meta in sorted(inputs.items(), key=lambda p: p[1]["draw"]):
        if meta["weight"] != w or meta["panel"] != "source":
            continue
        data = enc.load(key, meta)
        tensors = [torch.as_tensor(data[k], device=metric.DEVICE) for k in ("start", "observed", "valid")]
        u = torch.as_tensor(signed.before(key, data, meta)[1].reshape(-1, 5, 5, 2), device=metric.DEVICE)
        *_, z, a = signed.regression.signed.displacements(*tensors[:2], u, tensors[2])
        estimator.observe(z, a)
    ref = reference["heads"][str(w)]
    check(signed.regression.fit_state({"main": estimator})["main"] == ref["main"], "Different support fit")
    gram, decoder = estimator.gram, estimator.coefficients()
    wrong = torch.tensor(ref["random_sign"]["coefficients"], device=decoder.device, dtype=decoder.dtype)
    channels = dict(covariance=channel.Channel.fit(decoder, gram), euclidean=channel.Channel.fit(decoder),
                    random_sign=channel.Channel.fit(wrong, gram))
    report = {k: dict(w=v.decoder.tolist(), lift=v.lift.tolist(),
                      error=float((v.lift@v.decoder-torch.eye(2, device=decoder.device)).abs().max()))
              for k, v in channels.items()}
    check(all(v["error"] < 1.e-11 for v in report.values()), "Unidentified motor direction")
    return channels, report


@torch.no_grad()
def predict(model, first: Imagined, second: Imagined, goal: torch.Tensor, physical: torch.Tensor,
            channels: dict, coefficients: dict) -> tuple[np.ndarray, np.ndarray]:
    """Each forecast can use only the given history and the matching nominal prefix."""
    readers = {p.source: control.Readout.fitted(p.source, coefficients, goal.device)
               for p in channel.POLICIES.values()}
    stored = {m: r.retain(first) for m, r in readers.items()}
    forecasts, commands = [], []
    for k in range(1, 6):
        prefix = Imagined(second.start, second.predicted[:, :k], second.issued[:, :k])
        total = physical[:, :5*k].double().sum(1)
        corrected = {}
        for m, reader in readers.items():
            if k <= 4:
                corrected[m] = reader.current(prefix, stored[m])
            elif m == "frozen":
                corrected[m] = prefix.endpoint
            else:
                mode = reader.method
                v = memory.directions(prefix, mode, stored[m])
                w = torch.tensor(coefficients[f"1_5_{mode}"]["coef"]["joint"], dtype=torch.float64,
                                 device=goal.device)
                corrected[m] = memory.apply_readout(prefix.endpoint, v, w)
        z = torch.stack([channel.correct(p, channels, prefix.start, prefix.endpoint,
                                        corrected[p.source], total) for p in channel.POLICIES.values()])
        forecasts.append(z)
        if k < 5:
            a = prior.actor(model, z, goal, prefix.issued[:, -1], k)
            check(float((a[0]-second.issued[:, k]).abs().max()) < 1.e-4, "Changed original command")
            commands.append(a)
    return tuple(torch.stack(rows, 2).permute(1, 2, 0, 3).cpu().numpy() for rows in (forecasts, commands))


def measured_metrics(data: dict, z: np.ndarray, decoder: np.ndarray, lift: np.ndarray,
                     physical: np.ndarray) -> tuple[dict, dict]:
    """Cross-check visual residuals and motor displacements without modifying actor inputs."""
    full = data["valid"][100:, 4]
    start = data["start"][100:].astype(float)
    y = np.concatenate((start[:, None], data["observed"][100:]), axis=1)
    y -= start[:, None]
    x = z.astype(float)-start[:, None, None]
    estimate, target = x@decoder, y@decoder
    command = physical.reshape(len(x), 5, 5, 2).astype(float).sum(2).cumsum(1)
    i = NAMES.index("channel_ring")
    err = float(np.abs(estimate[:, :, i]-command).max())
    check(err < 1.e-5, "Lost requested direction")
    residual, measured = x-estimate@lift, y-target@lift
    j = NAMES.index("joint_ring")
    check(np.max(np.abs(residual[:, :, i]-residual[:, :, j])) < 1.e-5, "Changed uncorrected coordinates")
    other = motion.content.temporal(residual[full], measured[full])
    motor = motion.content.temporal(estimate[full], target[full])
    rank = np.array([spectrum(a)["rank"] for a in x[full, 4].transpose(1, 0, 2)])
    return dict(residual=other.mean(1), motor=motor.mean(1), rank=np.tile(rank, (int(full.sum()), 1))), dict(
        maximum=err, n=int(full.sum()))


def cell(key: str, meta: dict, original: dict, model, channels: dict, verify: bool) -> tuple[dict, dict]:
    data = enc.load(key, meta)
    slots, u = signed.before(key, data, meta)
    z, p, cmd, goal, physical = [torch.as_tensor(t, device=metric.DEVICE) for t in
                                (data["start"], data["path"], data["commands"], data["goal"], u)]
    first = Imagined(z[slots], p[slots], cmd[slots])
    second = Imagined(z[100:], p[100:], cmd[100:])
    coefficients = original["weights"][str(meta["weight"])]["frozen"]["fits"]
    pred, act = predict(model, first, second, goal[100:], physical[100:], channels, coefficients)
    entry = read(frames.DEV/frames.PANELS[meta["panel"]][0]/f"{key}-identity.json")
    steps = np.asarray(entry["trace"]["live_steps"])
    reached, live = [v[100:] for v in prior.masks(steps, data["plan"], data["slots"])]
    target, err = spin.translation.verify_reference(key, original["panels"][key], 100, pred, act, reached, live)
    with np.load(metric.CACHE/(key+".npz"), allow_pickle=False) as f:
        mask = f["plan"] == 1
        old = f["forecast"][mask, metric.ARMS.index("joint_ring")]
        i, t = f["index"][mask]-100, f["k"][mask]-1
        check(np.max(np.abs(old-pred[i, t, NAMES.index("joint_ring")])) < 1.e-6, "Changed joint readout")
    with patch.object(motion, "NAMES", NAMES):
        values = motion.metrics(data, steps, pred, act, target)
    base = channels["covariance"]
    metrics, info = measured_metrics(data, pred, base.decoder.cpu().numpy(), base.lift.cpu().numpy(), u[100:])
    values.update(metrics)
    hashes = signed_history_store(key, dict(forecast=pred, action=act, target=target,
                                            **{"metric_"+k: v for k, v in values.items()}), verify)
    return dict(weight=meta["weight"], panel=meta["panel"], draw=meta["draw"], actor_error=err,
                arrays=hashes, **info), values


def signed_history_store(key: str, arrays: dict, verify: bool) -> dict:
    path = CACHE/(key+".npz")
    hashes = {k: digest(t) for k, t in arrays.items()}
    if path.exists() or verify:
        with np.load(path, allow_pickle=False) as f:
            check(hashes == {k: digest(f[k]) for k in f.files}, "Changed forecasts")
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **arrays)
    return hashes


def summarize(results: dict, ref: dict) -> dict:
    summary = {}
    for label, weights in results.items():
        macro = {k: {m: float(np.mean([weights[str(w)]["scores"][k][m] for w in TRAIN])) for m in NAMES}
                 for k in weights["0"]["scores"]}
        for k in ("action", "temporal", "endpoint", "action_cosine"):
            for m, old in (("frozen", "frozen"), ("joint_ring", "ring_0")):
                check(abs(macro[k][m]-ref["panels"][label]["macro"][k][old]) < 1.e-6,
                      "Unreproduced reference")
        passed = {k: v["channel_ring"] >= v["frozen"] if k == "temporal" else v["channel_ring"] < v["frozen"]
                  for k, v in macro.items() if k in ("action", "temporal", "endpoint")}
        summary[label] = dict(macro=macro, weights=weights, passed=passed)
    return dict(panels=summary, fork=all(all(row["passed"].values()) for row in summary.values()))


@torch.no_grad()
def run(verify: bool) -> None:
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    gpu, sources = e1.bind_gpu(), versions()
    heads, original, earlier = read(signed.regression.OUTPUT), read(metric.OUTPUT), read(motion.OUTPUT)
    inputs, hashes = prior.inputs()
    check(heads["code"] == signed.regression.versions() and original["setup"] == metric.version()
          and earlier["code"] == motion.versions() and hashes == read(prior.OUTPUT)["inputs"]
          and gpu == heads["gpu"] == original["gpu"], "Unverified source statistics")
    CACHE.mkdir(parents=True, exist_ok=True)
    records, channels, results = {}, {}, {s: {} for s in motion.PANELS}
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            checkpoint = e1.checkpoint(enc.HOME, "pusht", w)
            sha = e1.sha256_file(enc.HOME/"checkpoints"/checkpoint)
            model = swm.wm.utils.load_pretrained(checkpoint).requires_grad_(False).eval().to(metric.DEVICE)
            fitted, channels[str(w)] = fit_channels(inputs, w, heads)
            for label in motion.PANELS:
                entries = []
                for key, meta in sorted(inputs.items(), key=lambda p: p[1]["draw"]):
                    if meta["weight"] != w or meta["panel"] != label:
                        continue
                    check(meta["checkpoint"] == sha, "Wrong weights")
                    records[key], values = cell(key, meta, original, model, fitted, verify)
                    entries.append(values)
                    print("Motion channel", key, flush=True)
                check(len(entries) == 6, "Incomplete panel")
                with patch.object(motion, "NAMES", NAMES):
                    table = motion.aggregate(entries, earlier["thresholds"][str(w)])
                for field in ("motor", "residual", "rank"):
                    a = np.concatenate([r[field] for r in entries])
                    table["counts"][field] = len(a)
                    table["scores"][field] = dict(zip(NAMES, a.mean(0).tolist(), strict=True))
                results[label][str(w)] = table
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(len(records) == 36 and sources == versions(), "Incomplete motion channel study")
    result = dict(scope="old_measured_prefix_control", methods=list(NAMES), code=sources, gpu=gpu,
                  records=records, channels=channels, **summarize(results, earlier))
    frames.save(OUTPUT, result, verify)
    print("Verified channel", len(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
