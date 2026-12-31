"""Reconstruct temporal learning with explicit histories and replay native controls."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.fft import dct
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_lewm_pusht as review
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_marker_panel import exact
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_push_stream as run

base = run.base
NAMES = ("original", "spectrum", "smooth", "online", "unfiltered", "reordered")


def independent_groups(design: dict) -> None:
    """Reconstruct first-occurrence sampling by frame permutation and stable unique."""
    training, reserved = base.restrictions()
    with h5py.File(base.DATA, "r", swmr=True) as f:
        episodes, lengths, t = [f[key][:] for key in ("episode_idx", "ep_len", "step_idx")]
    locked = base.selection(episodes, t, lengths, reserved)
    excluded = np.unique(np.concatenate([training, reserved, *(x[:, 1] for x in locked.values())]))
    check(digest(excluded) == design["excluded"] and design["arms"] == list(NAMES)
          and design["reset"] == 4, "Altered conditions")
    if design["pilot"]:
        check(design["selections"] == [locked["pilot"].tolist()]*2, "Changed trial rows")
        return
    seen = set(excluded.tolist())
    check(len(design["selections"]) == len(design["seeds"]) == 12, "Incomplete stream")
    eligible = np.flatnonzero(t + 25 < lengths[episodes])
    for j, selected in enumerate(design["selections"]):
        seed = 750031 + 97*j
        keys = eligible[~np.isin(episodes[eligible], list(seen))]
        rows = np.random.default_rng(seed).permutation(keys[:-1])
        first = np.unique(episodes[rows], return_index=True)[1]
        ids = np.sort(rows[np.sort(first)[:50]])
        expected = np.c_[ids, episodes[ids], t[ids]]
        check(design["seeds"][j] == seed and len(ids) == 50 and selected == expected.tolist()
              and not seen.intersection(episodes[ids]), "Unpaired or previously used origin")
        seen.update(episodes[ids].tolist())


def smooth() -> np.ndarray:
    """Frequency-domain power computed without the streaming implementation."""
    covariance = .85 ** np.abs(np.subtract.outer(np.arange(25), np.arange(25)))
    return np.diag(dct(dct(covariance, axis=0, norm="ortho"), axis=1, norm="ortho"))


def update(x: dict, scale: np.ndarray, name: str) -> list:
    """Take a DCT of only the observed prefix for each trajectory separately."""
    result = []
    for j, events in enumerate(x["hit"][:25].T):
        if not events.any() and name != "unfiltered":
            continue
        n = int(events.argmax())+1 if events.any() else 25
        check(x["alive"][:n, j].all() and not x["alive"][n:25, j].any(), "Noncausal action history")
        rows = list(range(n))
        if name == "reordered" and n > 3:
            rows[1:-1] = sorted(rows[1:-1], key=lambda i: i%2)
        y = (x["sent"][rows, j].astype(float)-scale[0])/scale[1]
        freq = dct(y, n=25, axis=0, norm="ortho")
        check(np.isclose((freq**2).sum(), (y**2).sum(), atol=1.e-10, rtol=1.e-12), "Energy mismatch")
        power = (freq**2).sum(1)
        if power.sum() > 0.:
            result.append(power / power.mean())
    return result


def totals(x: dict) -> dict:
    """First success, total success, plans and environment steps at native stops."""
    end = np.where(x["success"], x["hit"].argmax(0)+1, 0)
    steps = np.where(end > 0, end, 50)
    check(np.array_equal(steps, x["alive"].sum(0))
          and np.array_equal(x["hit"].sum(0), x["success"].astype(int)), "Unrecorded stop")
    return dict(success=int((end>0).sum()), first=int(((end>0)&(end<=25)).sum()), stops=end.tolist(),
                steps=int(steps.sum()), plans=int(len(end)+(steps>25).sum()))


def compare(x: dict, y: dict) -> dict:
    """A different success needs a motor change before either arm stopped."""
    n = min(len(x["alive"]), len(y["alive"]))
    live = x["alive"][:n] & y["alive"][:n]
    changed = (live & (x["sent"][:n] != y["sent"][:n]).any(-1)).any(0)
    d = x["success"].astype(int) - y["success"].astype(int)
    check((changed | (d == 0)).all(), "Unexplained outcome change")
    return dict(changed=int(changed.sum()), saved=int((d>0).sum()), lost=int((d<0).sum()),
                net=int(d.sum()), paired=d.tolist())


def statistics(rows: list) -> dict:
    """Distinguish independent capped reset streams from static batch-level effects."""
    if len(rows) != 12:
        raise ValueError("All three complete streams are required")
    draws = np.random.default_rng(451273).integers(12, size=(10000, 12))
    totals = {}
    for name in NAMES:
        parts = [b["methods"][name] for b in rows]
        totals[name] = {k: sum(p[k] for p in parts) for k in ("success", "first", "plans", "steps")}
        totals[name]["by_batch"] = [p["success"] for p in parts]
    effects = {}
    for key in rows[0]["contrasts"]:
        parts = [r["contrasts"][key] for r in rows]
        d = np.array([r["paired"] for r in parts])
        check(d.shape == (12, 50) and np.isin(d, (-1, 0, 1)).all(), "Missing cases")
        net = d.sum(1)
        item = {k: sum(r[k] for r in parts) for k in ("net", "saved", "lost", "changed")}
        check(int(net.sum()) == item["net"] == item["saved"]-item["lost"], "Inconsistent totals")
        item.update(by_batch=net.tolist(), rate=float(d.mean()))
        if key.startswith("online-"):
            streams = net.reshape(3, 4)
            item.update(by_stream=streams.sum(1).tolist(), after_start=int(streams[:, 1:].sum()),
                        p_stream=exact(streams.sum(1).tolist()))
        else:
            item.update(interval=np.quantile(net[draws].mean(1)/50, [.025, .975]).tolist(),
                        p=exact(net.tolist()), p_origin=exact(d.ravel().tolist()))
        effects[key] = item
    family = sorted((effects[k] for k in ("spectrum-original", "smooth-original")), key=lambda x: x["p"])
    family[0]["holm"] = min(1., 2*family[0]["p"])
    family[1]["holm"] = max(family[0]["holm"], family[1]["p"])
    return dict(totals=totals, effects=effects)


@torch.inference_mode()
def main() -> None:
    args = run.options()
    upstream, template, dataset, scale, calibrated, design = run.inputs(args.pilot)
    folder, cache = run.paths(args.pilot)
    manifest = signed(folder/"submitted.json")
    check(manifest["design"] == sha(folder/"design.json") and design == read(folder/"design.json"),
          "Different deployment conditions")
    review.splits(read(base.OUT/"dev/design.json"), scale)
    independent_groups(design)
    net = base.released.model()
    rows, used = [], set()
    for j, selection in enumerate(design["selections"]):
        if j%4 == 0:
            histories = {name: [smooth()]*25 for name in NAMES[3:]}
        cfg = run.configuration(template, design["seeds"][j], len(selection))
        buffers, results, checks, contributions = {}, {}, {}, {}
        ids = np.asarray(selection)[:, 0]
        with h5py.File(base.DATA, "r", swmr=True) as f:
            initial, goals = f["pixels"][ids], f["pixels"][ids+25]
        for name in NAMES:
            alias = "smooth" if j%4 == 0 and name in histories else name
            key = f"b{j:02d}-{alias}"
            file = folder/"runs"/(key+".json")
            item = signed(file)
            request = item["request"]
            expected = (np.mean(histories[name], axis=0) if name in histories else
                        calibrated.cpu().numpy() if name == "spectrum" else smooth())
            p = np.asarray(request["power"])
            mode = "original" if name == "original" else "spectrum"
            check(sha(file) == manifest["records"][key] and request["design"] == manifest["design"]
                  and request["mode"] == mode and request["tag"] == key and request["batch"] == j
                  and np.allclose(p, expected, rtol=1.e-12, atol=1.e-12), "Wrong update or transform")
            if name == alias:
                used.add(key)
                data = run.archive.retrieve(cache/(key+".npz"), item["arrays"])
                check(np.array_equal(initial, data["pixels"]) and np.array_equal(goals, data["goal"]),
                      "Changed origin or target")
                replayed = base.replay_world(upstream, cfg, dataset, dict(selection=selection),
                                             review.PhysicalReplay(data))
                check(all(np.array_equal(data[k], v) for k, v in replayed.items()), "Changed physical replay")
                power = torch.as_tensor(p, device="cuda:0")
                paths = review.stages(data, scale, mode, power, cfg.seed)
                checks[name] = review.official(data, cfg, upstream, mode, power, net, paths)
                buffers[name] = data
            else:
                buffers[name] = buffers[alias]
            results[name] = totals(buffers[name])
            if name in histories:
                extra = update(buffers[name], np.asarray(design["parent"]["scales"]), name)
                contributions[name] = dict(prior=len(histories[name]), additional=len(extra),
                                           error=float(abs(p-expected).max()))
                histories[name].extend(extra)
        contrasts = {}
        for method, reference in (("spectrum", "original"), ("smooth", "original"),
                                  *(("online", k) for k in NAMES if k != "online")):
            contrasts[method+"-"+reference] = compare(buffers[method], buffers[reference])
        rows.append(dict(methods=results, contrasts=contrasts, checks=checks, updates=contributions))
        print("Verified complete PushT batch", j, flush=True)
    check(used == set(manifest["records"]), "Missing execution")
    summary = {} if args.pilot else statistics(rows)
    run.seal(folder/"audit.json", dict(submitted=sha(folder/"submitted.json"), rows=rows, **summary),
             args.verify)


if __name__ == "__main__":
    main()
