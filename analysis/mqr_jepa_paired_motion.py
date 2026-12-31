"""Rebuild prior-only paired-view predictors, then score offline demonstrations independently."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_camera_scale as previous
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_paired_motion as run

pm, sha = run.pm, run.sha


def normalize(x: np.ndarray, stop: int) -> tuple:
    length = np.linalg.norm(x[:stop].reshape(-1, 192), axis=1)
    scale = float(np.sqrt(length @ length / len(length)))
    check(scale > 0 and np.isfinite(scale), "Zero visual motion")
    return x / scale, scale


def rotate(tokens: np.ndarray, order: list[int]) -> np.ndarray:
    """Double-precision planar sine and cosine, independent of the rational recurrence."""
    h = np.zeros((len(tokens), 192))
    last = np.ones((len(tokens), 1))
    for i in order:
        v = tokens[:, i]
        radius = np.linalg.norm(v, axis=1, keepdims=True)
        axis = np.divide(v, radius, out=np.zeros_like(v), where=radius > 0)
        angle = np.arctan(radius)
        a, b = np.cos(angle), np.sin(angle)
        parallel = (h*axis).sum(1, keepdims=True)
        h += axis*((a-1)*parallel+b*last)
        last = a*last-b*parallel
    result = np.column_stack((h, last))
    check(np.max(abs((result**2).sum(1)-1)) < 1.e-12, "Nonorthogonal history")
    return result


def features(camera: dict, weight: int, stop: int) -> tuple:
    z, raw = camera[str(weight)].astype(float), camera["raw"]
    c, vc = normalize(raw[:, -1]-raw[:, 5], stop)
    q, vq = normalize(z[:, -1]-z[:, 5], stop)
    d, vd = normalize(z[:, 1:6]-z[:, :5], stop)
    pair = np.column_stack([c, q])/np.sqrt(2)
    keys = dict(ring=rotate(d, [0, 1, 2, 3, 4]), swap=rotate(d, [0, 2, 1, 3, 4]))
    ema = np.einsum("k,nki->ni", .5**np.arange(5, 0, -1), d)
    for name, a in (("recent", d[:, 4]), ("sum", d.sum(1)), ("ema", ema), ("lag", d.reshape(len(z), -1))):
        h = np.column_stack((a, np.ones(len(z))))
        keys[name] = h/np.linalg.norm(h, axis=1, keepdims=True)
    x = {k: np.column_stack((pair, h))/np.sqrt(2.) for k, h in keys.items()}
    x.update(raw=c, z=q, pair=pair, untrained=x["ring"], ridge=pair,
             self=x["ring"], shuffled=x["ring"], frozen=x["ring"],
             ridge_matched=pair/np.sqrt(2.), swap_fit=x["swap"])
    return x, np.asarray((vc, vq, vd))


def teacher(camera: dict, weight: int, cut: int) -> tuple:
    z = camera[str(weight)].astype(float)
    parts, norm = zip(*(normalize(z[:, j]-z[:, 5], cut) for j in (6, 8, 10)))
    return np.column_stack(parts)/np.sqrt(3.), np.asarray(norm)


def shifted(ids: np.ndarray) -> np.ndarray:
    n = len(ids)
    for k in range(n-1, 0, -1):
        p = (np.arange(n)+k) % n
        if not np.any(ids[p] == ids):
            return p
    raise ValueError("Cannot construct negative pairs")


def coefficients(x: np.ndarray, y: np.ndarray) -> tuple:
    """Independent centered full-prefix normal equations for verification only."""
    a, b = x-x.mean(0), y-y.mean(0)
    gram = a.T@a + .01*len(a)*np.eye(x.shape[1])
    w = solve(gram, a.T@b, assume_a="pos")
    return w, y.mean(0)-x.mean(0)@w


def recover(x: np.ndarray, support: int) -> np.ndarray:
    """Independent distances. Recompute contested ties explicitly in double precision."""
    a, b = x[:support], x[support:]
    d = (a*a).sum(1)[None, :]+(b*b).sum(1)[:, None]-2*(b@a.T)
    order = np.argsort(d, axis=1, kind="stable")
    sorted_d = np.take_along_axis(d, order[:, :6], 1)
    for j in np.where(np.diff(sorted_d).min(1) <= 1.e-9)[0]:
        order[j] = np.lexsort((np.arange(len(a)), ((a-b[j])**2).sum(1)))
    return order[:, :5]


def moments(info: dict, count: int, x: dict, y: np.ndarray, scales: tuple) -> None:
    expected = {}
    for name in pm.LEARNED:
        d, k = x[name].shape[1], y.shape[1]
        expected[name] = 8*(d+k+d*d+d*k)
    check(info["state"] == expected and info["count"] == count and all(
          np.max(np.abs(v-info[k])) < 1.e-10 for k, v in zip(
              ("scale", "self_scale", "peer_scale"), scales, strict=True)), "Different state or normalization")


def stream(cfg: dict, book: dict, cache: Path, data: dict, names: tuple) -> tuple:
    a, b, w, tag = names
    start, stop = cfg["start"], cfg["stop"]
    ep = data[a]["starts"][:, 0]
    cut = np.count_nonzero(ep < start)
    x, s = features(data[a], w, cut)
    prior, ps = teacher(data[a], w, cut)
    y, ys = teacher(data[b], w, cut)
    mixed = np.empty_like(y)
    peak, fixed, count = 0., None, cut
    order = np.arange(cut)
    indices, predictions = [], []
    for e in range(start, stop, 4):
        info = book["batches"][str(e)][tag]
        moments(info, count, x, y, (s, ps, ys))
        mixed[order] = y[order[shifted(ep[order])]]
        row = run.store.retrieve(cache / tag / f"{e}.npz", info["arrays"])
        current = np.where((ep >= e) & (ep < e+4))[0]
        full = np.r_[np.arange(cut), current]
        check(np.array_equal(current, row["query"]) and np.array_equal(np.arange(cut), row["library"])
              and count == current[0] and not np.intersect1d(
                  data[a]["frames"][:count], data[a]["frames"][current]).size, "Cross-batch leakage")
        raw = row["predicted"]
        check(raw.shape == (len(pm.PREDICTIONS), len(current), 576) and np.isfinite(raw).all()
              and row["indices"].shape == (len(pm.METHODS), len(current), 5), "Malformed choices")
        reps = {k: x[k][full] for k in ("pair", "raw", "z", "untrained")}
        ring = coefficients(x["ring"][:count], y[:count])
        if fixed is None:
            fixed = ring
        for j, name in enumerate(pm.PREDICTIONS):
            if name in ("ring", "swap"):
                weight, bias = ring
            elif name == "frozen":
                weight, bias = fixed
            else:
                target = {"self": prior, "shuffled": mixed}.get(name, y)
                weight, bias = coefficients(x[name][:count], target[:count])
            predicted = x[name][full]@weight+bias
            peak = max(peak, float(np.max(np.abs(raw[j]-predicted[cut:]))))
            reps[name] = np.column_stack((reps["pair"], predicted))
            if name == "ring":
                reps["predicted"] = predicted
        for name, item in zip(pm.METHODS, row["indices"], strict=True):
            check(np.array_equal(item, recover(reps[name], cut)), "Unmatched retrieval "+name)
        indices.append(row["indices"])
        predictions.append(raw)
        order = current
        count += len(current)
    check(count == len(ep) and peak <= 1.e-8, "Missing prefix or mismatched paired predictions")
    moments(book["final"][tag], count, x, y, (s, ps, ys))
    return (dict(max_error=peak, state=book["final"][tag]["state"]),
            np.concatenate(indices, 1), np.concatenate(predictions, 1), y[cut:], prior[cut:])

def score(result: tuple, source: dict, old: dict, w: int) -> dict:
    """Only the scoring side ever opens pose or command labels."""
    _, neighbors, estimates, other, same = result
    ids = source["starts"][:, 0]
    commands = source["raw"][:, 25:]
    state = source["score_state"]
    out = {}
    for name, rows in zip(pm.METHODS, neighbors, strict=True):
        fields = {}
        for key, truth in (("command", commands), ("displacement", state[:, 10]-state[:, 5])):
            _, per = previous.camera.trial(truth, rows, ids, False)
            if name in ("z", "raw"):
                ref = old[name if name == "raw" else "z_"+str(w)]["difference_"+key]
                check(np.array_equal(per, ref), "Unchanged support baseline drifted")
            fields[key] = per[:, :2]
        different = np.any(np.sort(rows, 1) != np.sort(neighbors[pm.METHODS.index("ring")], 1), 1)
        fields["changed"] = np.asarray([different[ids[558:] == e].sum() for e in range(80, 136)])
        if name in pm.PREDICTIONS:
            y = same if name == "self" else other
            err = estimates[pm.PREDICTIONS.index(name)]-y
            def errors(t):
                return (t.reshape(-1, 3, 192)**2).mean(2)
            values = np.stack([errors(err), errors(y)], 2)
            per = np.asarray([values[ids[558:] == e].mean(0) for e in range(80, 136)])
            for j, h in enumerate((5, 15, 25)):
                fields[("own_" if name == "self" else "peer_")+str(h)] = per[:, j]
        out[name] = fields
    return out


def summary(panels: list[dict], original: np.ndarray) -> dict:
    """Episode means first. Keep views, weights and compared methods in the same time-block draws."""
    rng = np.random.default_rng(run.SEED)
    draws = rng.integers(0, 14, size=(10000, 14))
    stats = {}
    for name in pm.METHODS:
        values = {}
        for field in panels[0][name]:
            x = np.mean([p[name][field] for p in panels], axis=0)
            if field == "changed":
                values[field] = int(sum(p[name][field].sum() for p in panels))
                continue
            check(x.shape == (56, 2) and np.isfinite(x).all() and x[:, 1].sum() > 0, "Invalid motion labels")
            values[field] = dict(relative=float(x[:, 0].sum()/x[:, 1].sum()),
                                 original=float(x[original, 0].sum()/x[original, 1].sum()),
                                 equal_stream=float(np.mean([p[name][field][:, 0].sum() /
                                                             p[name][field][:, 1].sum() for p in panels])))
            if field not in ("command", "displacement"):
                continue
            ring = np.mean([p["ring"][field] for p in panels], axis=0)
            check(np.array_equal(x[:, 1], ring[:, 1]), "Different baseline denominator")
            diff = ring[:, 0]-x[:, 0]
            blocks, base = [m.reshape(14, 4).sum(1) for m in (diff, x[:, 1])]
            boot = blocks[draws].sum(1)/base[draws].sum(1)
            values[field].update(ring_minus=float(diff.sum()/x[:, 1].sum()),
                                 conditional=np.quantile(boot, [.025, .975]).tolist(),
                                 wins=int((diff < 0).sum()), losses=int((diff > 0).sum()),
                                 batch_wins=int((blocks < 0).sum()), batch_losses=int((blocks > 0).sum()))
        stats[name] = values
    return stats


def audit(args) -> None:
    out, cache, start, stop, weights = run.layout(args.pilot)
    cfg, submitted = read(out / "design.json"), out / "submitted.json"
    book = run.source.frozen.fit.rgb.verified(submitted)
    check(cfg == run.design(args.pilot, cfg["gpu"]) and book["design"] == sha(out / "design.json")
          and set(book["batches"]) == set(map(str, range(start, stop, 4))), "Incomplete paired stream")
    data = run.cameras(stop)
    keys = run.stream_keys(weights)
    names = {k[-1] for k in keys}
    check(all(set(v) == names for v in [book["final"], *book["batches"].values()])
          and digest(data[run.VIEWS[0]]["frames"]) == book["frames"], "Changed camera roster")
    verified = {}
    for entry in keys:
        verified[entry[-1]] = stream(cfg, book, cache, data, entry)
        print("Rebuilt cross-view motion", entry[-1], flush=True)
    result = dict(source=sha(submitted), verification={k: x[0] for k, x in verified.items()})
    if not args.pilot:
        original = previous.frozen.source_test()
        check(np.array_equal(original, np.arange(42, 56)), "Changed source test mapping")
        old = run.source.frozen.fit.rgb.verified(run.source.OUT / "scores.json")
        outputs, by_camera = {}, {}
        for a in run.VIEWS:
            labels = run.source.clips.corpus(a)
            check(all(np.array_equal(labels[k], data[a][k]) for k in ("starts", "frames")),
                  "Mismatched frame and control stream")
            records = []
            for view, _, w, tag in keys:
                if view == a:
                    scored = score(verified[tag], labels, old["views"][a]["per_episode"], w)
                    records.append(scored)
                    outputs[tag] = scored
            by_camera[a] = summary(records, original)
        result.update(views=by_camera, overall=summary(list(outputs.values()), original),
                      per_stream={k: summary([v], original) for k, v in outputs.items()},
                      episodes={k: {name: {h: x.tolist() for h, x in row.items()} for name, row in v.items()}
                                for k, v in outputs.items()})
    check(cfg == run.design(args.pilot, cfg["gpu"]) and book == read(submitted), "Changing transfer inputs")
    run.sim.write(out / "scores.json", result, args.verify)
    print("Verified prequential paired-camera decisions", len(verified), flush=True)


if __name__ == "__main__":
    audit(run.options())
