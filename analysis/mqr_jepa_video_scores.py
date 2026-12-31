"""Score previously sealed conditional predictions and goal-dependent identification."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_video_memory as audit
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed

run, vm = audit.run, audit.vm
METHODS = ("hold", "lewm") + run.MODES
GOALS = ("true", "wrong", "shift", "zero")


def correct(cost: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Credit tied minima equally. Each row contains four candidate costs."""
    check(cost.shape == (len(labels), 4) and np.isfinite(cost).all()
          and np.isin(labels, np.arange(4)).all(), "Invalid choices")
    best = cost == cost.min(1, keepdims=True)
    return best[np.arange(len(labels)), labels] / best.sum(1)


def next_episode(ids: np.ndarray) -> np.ndarray:
    """Move to the next episode within the same evaluation batch."""
    indices = np.arange(len(ids))
    foreign = indices.copy()
    for e in np.unique(ids):
        here = indices[ids == e]
        other = indices[ids == e//4*4 + (e+1)%4]
        check(len(other) > 0, "Missing paired episode")
        foreign[here] = other[np.arange(len(here)) % len(other)]
    check((ids != ids[foreign]).all() and np.array_equal(ids // 4, ids[foreign] // 4),
          "Wrong pairing")
    return foreign


def action_costs(options: np.ndarray, history: np.ndarray, stats: np.ndarray) -> dict:
    raw = options.reshape(-1, 4, 25, 2).astype(float) * stats[1] + stats[0]
    d = np.diff(raw, axis=2)
    old = history[:, -1, -2:].astype(float) * stats[1] + stats[0]
    again = ((raw.astype(np.float32).astype(float) - stats[0]) / stats[1]).astype(np.float32)
    return dict(first=np.square(raw[:, :, 0] - old[:, None]).sum(-1),
                change=np.square(d).sum((2, 3)), curvature=np.square(np.diff(d, axis=2)).sum((2, 3)),
                sqrt=np.sqrt(abs(d)).sum((2, 3)), log=np.log(1.e-8 + d*d).sum((2, 3)),
                rounding=(again != options.reshape(raw.shape)).sum((2, 3)))


def mean_by_episode(values: np.ndarray, ids: np.ndarray) -> np.ndarray:
    check(len(values) == len(ids), "Missing windows")
    return np.stack([values[ids == i].mean(0) for i in np.unique(ids)])


def spectrum(x: np.ndarray) -> dict:
    """Entropy rank of the covariance over recorded windows at horizon 25."""
    centered = x.astype(float) - x.mean(0, dtype=float)
    values = np.linalg.svd(centered, compute_uv=False)**2
    energy = values.sum()
    if not energy:
        return dict(variance=0., rank=0.)
    p = values[values>0] / energy
    return dict(variance=float(energy / centered.size), rank=float(np.exp(-p @ np.log(p))))


def inspect(estimate: np.ndarray, choices: np.ndarray, target: np.ndarray, ids: np.ndarray,
            labels: np.ndarray, goals: dict) -> tuple[dict, dict]:
    """Per-episode MSE curves and choice scores with correctly paired and decoy targets."""
    check(estimate.shape == target.shape == (len(ids), 5, 192) and choices.shape == (len(ids), 4, 192),
          "Output length error")
    mse = np.square(estimate.astype(float)-target).mean(-1)
    table = {"error": mean_by_episode(mse, ids)}
    variants, predictions = {}, {}
    for name, goal in goals.items():
        loss = ((choices.astype(float) - goal[:, None])**2).sum(-1)
        variants[name] = correct(loss, labels)
        table[name] = mean_by_episode(variants[name], ids)
        predictions[name] = loss.argmin(1)
    diff = variants["true"] - variants["shift"]
    sig = spectrum(estimate[:, -1])
    meta = dict(changed=int(np.sum(predictions["true"] != predictions["shift"])),
                saved=int(np.sum(diff > 0)), lost=int(np.sum(diff < 0)),
                predicted=sig, recorded=spectrum(target[:, -1]),
                guesses=digest(predictions["true"]))
    return table, meta


def learned(folder, cache, submission, view, seed):
    for arm in vm.ARMS:
        key = f"{seed}-{arm}"
        record, prefix = audit.submitted(folder, cache, submission, view, key)
        pieces = [run.archive.retrieve(prefix / str(k) / "predictions.npz", item["outputs"])
                  for k, item in enumerate(record["batches"])]
        for name in (("ring", "fixed") + vm.INTERVENTIONS if arm == "ring" else (arm,)):
            yield name, np.concatenate([x[name] for x in pieces]), np.concatenate(
                [x[name+"_choices"] for x in pieces])


def summarize(row: dict, held: dict) -> dict:
    mse = row["error"].mean(0)
    return dict(mse=mse.tolist(), relative=(mse / held["error"].mean(0)).tolist(),
                **{k: float(row[k].mean()) for k in GOALS})


def scores(cfg: dict, table: dict, videos: dict, folder: Path, cache: Path, sub: dict) -> dict:
    pilot = cfg["pilot"]
    ids = table["starts"][:, 0]
    s = slice(run.batches(ids, pilot)[0][0], None)
    ids = ids[s]
    other = next_episode(ids)
    options, label = audit.candidates(table["actions"][:, 5:], table["statistics"])
    ac = action_costs(options[s], table["actions"][s, :5], table["statistics"])
    blind = {k: mean_by_episode(correct(v, label[s]), ids) for k, v in ac.items()}
    check(np.all(blind["first"] == .25), "Boundary confound")
    records, stats, summaries, contents = {}, {}, {}, {}
    for view in cfg["views"]:
        z = videos[view]["z"][s].astype(float)
        target = z[:, 6:] - z[:, 5:6]
        goals = dict(true=target[:, -1], wrong=z[other, -1] - z[:, 5],
                     shift=target[other, -1], zero=np.zeros_like(target[:, -1]))
        code = z[:, 3:6].reshape(-1, 192)
        contents[view] = dict(visible=spectrum(code), movement=spectrum(target[:, -1]))
        opt = run.archive.retrieve(cache / view / "candidates.npz", sub["views"][view]["candidate"])
        raw = videos[view]["rollout"][s] - z[:, 5:6]
        raw_options = opt["rollout"][s, :, -1] - z[:, 5:6]
        for seed in cfg["seeds"]:
            tag = f"{view}/{seed}"

            def entries():
                yield "hold", np.zeros_like(raw), np.zeros_like(raw_options)
                yield "lewm", raw, raw_options
                yield from learned(folder, cache, sub, view, seed)

            part, description = {}, {}
            for method, forecast, candidate in entries():
                part[method], description[method] = inspect(forecast, candidate, target, ids, label[s], goals)
            check(set(part) == set(METHODS) and np.all(part["hold"]["true"] == .25),
                  "Missing controls or unequal ties")
            records[tag], stats[tag] = part, description
            summaries[tag] = {k: summarize(d, part["hold"]) for k, d in part.items()}
    projected = {k: {name: np.stack([x[k][name] for x in records.values()])
                      for name in ("error",) + GOALS} for k in METHODS}
    denom = projected["hold"]["error"]
    average = {}
    for k, d in projected.items():
        rel = d["error"].mean(1) / denom.mean(1)
        m = d["true"].mean(1)
        average[k] = dict(relative=rel.mean(0).tolist(), **{name: float(d[name].mean()) for name in GOALS},
                          by_view={v: dict(relative=rel[j:j+len(cfg["seeds"])].mean(0).tolist(),
                                           true=float(m[j:j+len(cfg["seeds"])].mean()))
                                   for j, v in zip(range(0, len(records), len(cfg["seeds"])),
                                                   cfg["views"], strict=True)})
    comp = intervals(projected, blind, len(ids)) if not pilot else {}
    shortcut = {k: float(x.mean()) for k, x in blind.items()}
    passed = {k: average["ring"]["relative"][-1] < average[k]["relative"][-1]
              and average["ring"]["true"] > average[k]["true"] for k in METHODS if k != "ring"}
    goal = average["ring"]["true"] > max(max(shortcut.values()), average["ring"]["shift"])
    eligible = not pilot and goal and passed["lewm"] and passed["last"]
    return dict(episodes=np.unique(ids).tolist(), windows=len(ids), average=average, by_run=summaries,
                inputs=contents, interventions=stats, action_only=shortcut, intervals=comp, passed=passed,
                goal_check=goal, eligible=eligible, data={k: {name: x.tolist() for name, x in d.items()}
                                                        for k, d in projected.items()},
                blind={name: x.tolist() for name, x in blind.items()})


def intervals(rows: dict, blind: dict, n: int) -> dict:
    """Paired bootstrap of complete four-episode blocks conditional on the update path."""
    check(rows["ring"]["true"].shape == (6, 56) and n == 351, "Wrong review stream")
    samples = np.random.default_rng(738911).integers(14, size=(10000, 14))

    def blocks(x):
        return x.reshape(len(x), 14, 4).mean(-1)

    def describe(values):
        return np.quantile(values, [.025, .975]).tolist()

    def acc(x):
        return blocks(x).mean(0)[samples].mean(1)

    m = rows["ring"]
    den = blocks(rows["hold"]["error"][:, :, -1])[:, samples].mean(-1)
    results = {}
    for name, other in rows.items():
        if name == "ring":
            continue
        loss = blocks((m["error"]-other["error"])[:, :, -1])
        delta = m["true"] - other["true"]
        results[name] = dict(relative=describe((loss[:, samples].mean(-1)/den).mean(0)),
                             true=describe(acc(delta)),
                             batches_better=dict(mse=int((loss.mean(0)<0).sum()),
                                                 true=int((blocks(delta).mean(0)>0).sum())))
    results["wrong_displacement"] = describe(acc(m["true"]-m["shift"]))
    results["action"] = {name: describe(acc(m["true"]-x)) for name, x in blind.items()}
    return results


def main() -> None:
    args = run.options()
    folder, cache = run.paths(args.pilot)
    check_audit = signed(folder / "audit.json")
    sub = signed(folder / "submitted.json")
    cfg = read(folder / "design.json")
    expected, table, videos = run.inputs(args.pilot, cfg["gpu"])
    check(check_audit["submitted"] == sha(folder / "submitted.json") and cfg == expected
          and sub["design"] == sha(folder / "design.json"), "Unverified predictions")
    answer = scores(cfg, table, videos, folder, cache, sub)
    answer.update(audit=sha(folder / "audit.json"), code=sha(Path(__file__)),
                  tests=sha(ROOT / "test_mqr_jepa_video_scores.py"))
    run.seal(folder / "scores.json", answer, args.verify)
    print("Verified real video comparisons", len(answer["episodes"]), answer["windows"])


if __name__ == "__main__":
    main()
