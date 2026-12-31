"""Replay real-video content probes, with independent red masks and SVD inversion."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_video_content as run

archive, vm = run.archive, run.vm


def labels(rgb: np.ndarray, threshold: int) -> dict:
    """Count red pixels independently by flat bin index, with no region selection."""
    y, count, touch = [], [], []
    for image in rgb:
        r, g, b = image.astype(np.int16).transpose(2, 0, 1)
        row, col = np.nonzero((r - g > threshold) & (r - b > threshold))
        mask = np.bincount(row // 16 * 14 + col // 16, minlength=196) / 256.
        x, v = (col.mean(), row.mean()) if len(row) else (0., 0.)
        y.append(np.r_[mask, x, v])
        count.append(len(row))
        touch.append(np.isin(row, (0, 223)).any() or np.isin(col, (0, 223)).any())
    return dict(target=np.array(y), count=np.array(count), border=np.array(touch))


def svd(x: np.ndarray, y: np.ndarray) -> tuple:
    """Evaluate the exact ridge filter on nonzero and null singular directions."""
    x, y = x.astype(float), y.astype(float)
    mean, base = x.mean(0), y.mean(0)
    scale = np.maximum(x.std(0), 1.e-10)
    u, s, v = np.linalg.svd((x - mean) / scale, full_matrices=False)
    w = (v.T * (s / (s*s + .01*len(x)))) @ (u.T @ (y - base)) / scale[:, None]
    return w, base - mean @ w


def short_context(table: dict, data: dict, cut: int) -> tuple:
    """Independent standardization using support rows and the single two-axis action."""
    u, z = table["actions"].astype(float), data["z"].astype(float)
    current = z[:, 5] - z[:cut, 5].mean(0)
    commands = u[:, 5:]
    cumulative = commands.reshape(-1, 5, 5, 2).sum(2).cumsum(1)

    def rms(x):
        return max(np.sqrt(np.mean(np.square(x[:cut]))), 1.e-8)

    def limit(x, scale):
        x = x / scale
        return x / np.maximum(1., np.linalg.norm(x, axis=-1, keepdims=True)/(4*np.sqrt(x.shape[-1])))

    actions = np.concatenate((limit(commands, rms(commands)), limit(cumulative, rms(cumulative))), axis=2)
    event = np.zeros((len(z), 5, 394))
    event[:, 4, 8:10] = limit(u[:, 4, 8:10], rms(u[:, :5]))
    return limit(current, rms(current)), event, actions, rms(z[:, 6:] - z[:, 5:6])


@torch.no_grad()
def verify_raw(pilot: int, table: dict, data: dict, raw: list, cut: int) -> float:
    bounds = run.video.batches(table["starts"][:, 0], pilot)
    folder, cache = run.video.paths(int(bool(pilot)))
    book = signed(folder / "submitted.json")
    current, events, commands, amplitude = short_context(table, data, cut)
    contexts, scale = run.short_inputs(pilot, table, data)
    gaps = [abs(scale.item() - amplitude)]
    net = vm.Predictor("ring").eval().requires_grad_(False).cuda()
    for seed, entry in enumerate(raw):
        for kind in vm.ARMS:
            info, place = run.previous.submitted(folder, cache, book, run.VIEW, f"{seed}-{kind}")
            for index, item in enumerate(info["batches"]):
                a, b = bounds[index]
                original = archive.retrieve(place / str(index) / "predictions.npz", item["outputs"])
                for k, v in original.items():
                    if k.endswith("_choices"):
                        continue
                    check(np.array_equal(entry[k][a-cut:b-cut], v[:, [0, 2, 4]]), "Changed factual forecast")
        for k, (path, records) in run.short_records(pilot, seed).items():
            ctx = contexts[k]
            target = events if k == "previous" else np.zeros_like(events)
            check(not ctx.world.any(), "Rollout in short context")
            for t, expected in ((ctx.current, current), (ctx.events, target), (ctx.controls, commands)):
                gaps.append(float(np.max(abs(t.cpu().numpy() - expected))))
            for index, (a, b) in enumerate(bounds):
                params = run.weights(path, records, index, (a, b))
                net.load_state_dict({n: torch.from_numpy(v) for n, v in params.items()})
                y = run.previous.replay_model(net, ctx.subset(slice(a, b)))[:, ::2] * scale
                check(np.array_equal(y.cpu().numpy(), entry[k][a-cut:b-cut]), "Changed short-context forecast")
    check(max(gaps) < 1.e-5, "Invalid current or single-command normalization")
    return max(gaps)


def verify_projection(table: dict, data: dict, lookup: tuple, measured: dict, cut: int,
                      raw: list, out: dict) -> float:
    _, inv, support, codes = lookup
    valid = np.flatnonzero(measured["count"][support] > 0)
    w, b = svd(codes[support], measured["target"][support, :196])
    j, c = svd(codes[support[valid]], measured["target"][support[valid], 196:])
    w, b = np.column_stack((w, j)), np.r_[b, c]
    differences = []

    def same(name, v):
        actual = out[name]
        check(v.shape == actual.shape, "Wrong number of forecast values")
        gap = float((np.abs(actual - v)/(1. + np.abs(v))).max())
        check(gap < 1.e-7, f"Unexpected projection {name} {gap}")
        differences.append(gap)

    same("weight", w)
    same("bias", b)
    now = data["z"][:, 5].astype(float)
    decoded = now @ w + b
    lag = decoded - (data["z"][:, 4].astype(float) @ w + b)
    same("origin", decoded[cut:])
    same("hold", np.zeros((1, len(now) - cut, 3, 198)))
    for name in run.LEARNED:
        same(name, np.stack([(now[cut:, None] + x[name]) @ w + b - decoded[cut:, None] for x in raw]))
    ids = table["starts"][cut:, 0]
    other = []
    for e, t in table["starts"][cut:]:
        bucket = np.flatnonzero(ids == e//4*4 + (e+1)%4)
        other.append(bucket[(t//25) % len(bucket)])
    z = data["z"][cut:, (6, 8, 10)]
    for name, codes in (("observed", z), ("other", z[other]), ("lewm", data["rollout"][cut:, (0, 2, 4)])):
        same(name, (codes.astype(float) @ w + b - decoded[cut:, None])[None])
    same("velocity", (lag[cut:, None] * np.array([1., 3., 5.])[None, :, None])[None])
    output = {k: [] for k in ("shrink", "commands", "ridge")}
    for j, index in enumerate((6, 8, 10)):
        start, finish = inv[:cut, 5], inv[:cut, index]
        rows = (measured["count"][start] > 0) & (measured["count"][finish] > 0)
        y = measured["target"][finish[rows]]
        change = y - measured["target"][start[rows]]
        base = y.mean(0) - decoded
        shrink = np.empty_like(decoded[cut:])
        for s in (slice(None, 196), slice(196, None)):
            d = base[:cut][rows, s].reshape(-1)
            a = (d @ change[:, s].reshape(-1))/max(d @ d, 1.e-12)
            shrink[:, s] = base[cut:, s] * max(0., min(1., a))
        output["shrink"].append(shrink)
        future = table["actions"].astype(float).reshape(len(now), 50, 2)[:, 25:30+10*j].sum(1)
        for key, features in (("commands", future), ("ridge", np.c_[decoded, lag, future])):
            f, g = svd(features[:cut][rows], change)
            output[key].append(features[cut:] @ f + g)
    for k, v in output.items():
        same(k, np.stack(v, axis=1)[None])
    return max(differences)


def by_episode(x: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Collapse seeds, then windows within each episode before resampling."""
    if x.ndim != 2 or x.shape[1] != len(ids):
        raise ValueError("Expected [replicate, window]")
    return np.array([x[:, ids == k].mean() for k in np.unique(ids)])


def summarize(delta: np.ndarray, origin: np.ndarray, initial: np.ndarray, final: np.ndarray,
              valid: np.ndarray, ids: np.ndarray, strata: dict) -> tuple:
    """Use a common true visible-motion denominator, including all zero-motion windows."""
    dy = final - initial
    mask = delta[:, :, :196]
    truth = dy[:, :196]
    actual = origin[:, :196] + mask
    per = lambda v: by_episode(v, ids)
    err = per(np.square(mask - truth).mean(-1))
    absolute = per(np.square(actual - final[:, :196]).mean(-1))
    clip = per(np.square(np.clip(actual, 0., 1.) - final[:, :196]).mean(-1))
    base = per(np.square(truth).mean(-1)[None])
    denom = base.mean()
    check(denom > 0, "No measured motion")
    norm = np.linalg.norm(dy[:, 196:], axis=1)
    motion = np.linalg.norm(delta[:, :, 196:] - dy[:, 196:], axis=2)**2
    center = float(np.sqrt(by_episode(motion[:, valid], ids[valid]).mean())) if valid.any() else None
    entry = dict(ratio=float(err.mean()/denom), mse=float(err.mean()), absolute=float(absolute.mean()),
                 clipped=float(clip.mean()), energy=float(per(np.square(mask).mean(-1)).mean()/denom),
                 inner=float(per((mask*truth).mean(-1)).mean()/denom),
                 center=center, visible=int(valid.sum()), movement=float(norm[valid].mean()) if valid.any() else None)
    split = {}
    for key, ok in strata.items():
        scale = np.square(truth[ok]).mean() if ok.any() else 0.
        split[key] = dict(n=int(ok.sum()), ratio=float(np.square(mask[:, ok]-truth[ok]).mean()/scale)
                          if scale > 0 else None)
    entry["strata"] = split
    return entry, err, base


def statistics(entries: dict, measured: dict, inv: np.ndarray, support: np.ndarray,
               ids: np.ndarray, cut: int) -> tuple:
    labels = measured["target"][inv[cut:]]
    counts = measured["count"][inv[cut:]]
    start = labels[:, 5]
    row_values, scores = {}, {}
    fit = measured["target"][support, :196].mean(0)
    large = np.unique(inv[cut:])
    quality = dict(frames=len(large), empty=int((measured["count"][large] == 0).sum()),
                   small=int((measured["count"][large] < 200).sum()), edge=int(measured["border"][large].sum()))
    n = len(np.unique(ids))
    check(n % 4 == 0, "Partial update batch")
    rng = np.random.default_rng(214089)
    sample = rng.integers(n//4, size=(10000, n//4))
    for j, horizon in enumerate(run.TIMES):
        end = 6 + 2*j
        target = labels[:, end]
        area = counts[:, (5, end)]
        valid = (area > 0).all(1)
        move = np.linalg.norm(target[:, 196:] - start[:, 196:], axis=1)
        stable = abs(area[:, 1] - area[:, 0]) * 10 <= area[:, 0]
        strata = dict(small=valid & (move <= 2.), medium=valid & (move > 2.) & (move <= 8.),
                      large=valid & (move > 8.), stable=valid & stable, changing=valid & ~stable)
        result, arrays = {}, {}
        for key in run.METHODS:
            entry, error, base = summarize(entries[key][:, :, j], entries["origin"], start, target,
                                           valid, ids, strata)
            arrays[key] = error
            result[key] = entry
        block = lambda x: x.reshape(-1, 4).mean(1)[sample].mean(1)
        denom = block(base)
        check(denom.min() > 0, "Undefined bootstrap")
        for k, v in arrays.items():
            result[k]["interval"] = np.quantile(block(v)/denom, [.025, .975]).tolist()
            result[k]["ring_minus"] = np.quantile(block(arrays["ring"] - v)/denom, [.025, .975]).tolist()
            row_values[f"{horizon}-{k}"] = v
        def absolute(x):
            return float(by_episode(np.square(x - target[:, :196]).mean(1)[None], ids).mean())
        privileged = dict(empty=absolute(0.), constant=absolute(fit), visible_hold=absolute(start[:, :196]))
        passed = (result["observed"]["absolute"] < min(privileged["empty"], privileged["constant"],
                                                       result["other"]["absolute"])
                  and result["observed"]["ratio"] < 1.)
        scores[str(horizon)] = dict(metrics=result, controls=privileged, probe=passed)
    return dict(scores=scores, quality=quality), row_values


def main() -> None:
    a, gpu = run.video.options(), run.source.visual.setup()
    cfg, table, data = run.inputs(a.pilot, gpu)
    root, cache = run.paths(a.pilot)
    book = signed(root / "submitted.json")
    check(book["design"] == sha(root / "design.json") and cfg == read(root / "design.json"),
          "Changed decoder protocol")
    mapping = run.code_indices(table, data, cfg)
    frames, inv, support, _ = mapping
    cut = run.video.batches(table["starts"][:, 0], a.pilot)[0][0]
    raw = [archive.retrieve(cache / f"forecasts{j}.npz", m) for j, m in enumerate(book["entries"])]
    check(len(raw) == len(cfg["seeds"]), "Missing adaptation")
    peak = verify_raw(a.pilot, table, data, raw, cut)
    ids = table["starts"][cut:, 0]
    rgb = run.camera(frames, a.pilot)
    rows, results = {}, {}
    for level in run.LEVELS:
        k = str(level)
        record = book["thresholds"][k]
        y = archive.retrieve(cache / f"labels{level}.npz", record["labels"])
        check(all(np.array_equal(y[m], v) for m, v in labels(rgb, level).items()), "Bad red pixel count")
        pred = archive.retrieve(cache / f"content{level}.npz", record["decoded"])
        gap = verify_projection(table, data, mapping, y, cut, raw, pred)
        result, errors = statistics(pred, y, inv, support, ids, cut)
        results[k] = dict(gap=gap, **result)
        rows[k] = archive.retain(cache / f"episodes{level}.npz", errors, a.verify)
        print("Verified visible-content readout", level, flush=True)
    run.seal(root / "audit.json", dict(submitted=sha(root / "submitted.json"), rows=rows, peak=peak,
                                       scores=results, windows=len(ids), support=len(support)), a.verify)


if __name__ == "__main__":
    main()
