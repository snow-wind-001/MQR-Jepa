"""Independently check node 08 logs and release only aggregate measurements.

No policy, simulator or experiment modules are imported. The full audit
reconstructs yaw decisions, regressions and prediction errors in complex
coordinates. For blind streams only episode means and routing events exist.
With only the published files --verify explicitly limits itself to consistency.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import groupby
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "skill_checkpoints/bimanual08"
TASKS = ("letters", "stack", "rod", "cube")
COUNT = dict(zip(TASKS, (4, 3, 1, 2)))
LIMIT = dict(zip(TASKS, (1.36, 1.36, .65, math.pi)))
BIAS = dict(zip(TASKS, (0., 9., -9., 12.)))
SHIFTED = ("grow", "cache", "fixed", "single", "frozen", "geometry")
KEYED = [f"{m}_shift" for m in SHIFTED] + ["grow_clean"]
BLIND = ("ring", "cache", "replace", "immediate", "frozen")
RAW = ["source", *KEYED, *(f"blind_{m}" for m in BLIND)]
THRESHOLD = 2 - 2 * math.cos(math.radians(3))
PHASES = ("support", "immediate", "new", "return")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(actual, expected, label: str) -> None:
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape and np.allclose(a, b, atol=1e-10, rtol=0), label)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def score(rows: list[dict]) -> dict:
    """Each episode counts once, irrespective of its number of yaw commands."""
    require(rows and all(type(r["ok"]) is bool for r in rows), "Invalid outcome")
    return dict(success=sum(r["ok"] for r in rows), n=len(rows))


def paired(first: list[dict], second: list[dict]) -> dict:
    """First arm relative to the second on the same task and start."""
    pairs = list(zip(first, second, strict=True))
    require(all(x["index"] == y["index"] and x.get("task") == y.get("task")
                for x, y in pairs), "Unpaired starts")
    saved = sum(x["ok"] and not y["ok"] for x, y in pairs)
    lost = sum(y["ok"] and not x["ok"] for x, y in pairs)
    return dict(n=len(pairs), saved=saved, lost=lost, net=saved-lost)


@lru_cache(maxsize=2)
def projection(seed: int) -> np.ndarray:
    """Only the original CPU random-number generator needs PyTorch."""
    import torch
    rng = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(8, 3, generator=rng, dtype=torch.float32) / math.sqrt(3)).double().numpy()


@lru_cache(maxsize=4096)
def features(yaw: float, seed: int) -> np.ndarray:
    """Rebuild the two event writes by scalar Givens rotations on each plane."""
    weights = projection(seed)
    state = np.full(8, float(np.float32(8 ** -.5)))
    for token in ((math.cos(yaw), math.sin(yaw), 0.), (0., 0., 1.)):
        angles = .65 * np.tanh(weights @ token)
        for plane, angle in enumerate(angles):
            i = 2 * (plane % 4) + plane // 4
            j = (i + 1) % 8
            v = complex(state[i], state[j]) * np.exp(1j * angle)
            state[i], state[j] = v.real, v.imag
    return state


def correction(yaw: float, weights: np.ndarray | None, seed: int = 871) -> complex:
    if weights is None:
        return 0j
    return weights[0] if len(weights) == 1 else features(yaw, seed) @ weights


def refit(rows: list[dict], base: np.ndarray | None = None, cache: bool = False) -> np.ndarray:
    """Recompute the complex ridge solution from only the preceding support rows."""
    obs = [obs for r in rows for obs in r["observations"]]
    h = np.stack([[1.] if cache else features(y, 870 if base is None else 871)
                  for y, _, _ in obs])
    target = [np.exp(1j*(f-y-a)) - 1 - correction(y, base, 870) for y, a, f in obs]
    return np.linalg.solve(h.T @ h + .005*np.eye(h.shape[1]), h.T @ target)


def columns(w: np.ndarray) -> np.ndarray:
    return np.column_stack((w.real, w.imag))


def check_block(rows: list[dict], task: str, indices: range, base: np.ndarray | None,
                head: np.ndarray | None, source: bool = False) -> dict:
    require([r["index"] for r in rows] == list(indices), f"{task} order")
    errors, yaw_abs, action_delta = [], [], []
    for row in rows:
        require(len(row["observations"]) == COUNT[task], f"{task} action count")
        sse = []
        for y, a, f in row["observations"]:
            prior = 1 + correction(y, base, 870)
            value = prior + correction(y, head)
            expected = -np.angle(value * np.exp(1j*y))
            muted = -np.angle(prior * np.exp(1j*y))
            command, muted = np.clip([expected, muted], -LIMIT[task], LIMIT[task])
            close(a, command, f"{task} {row['index']} applied yaw")
            action_delta.append(abs(math.degrees(np.angle(np.exp(1j*(a-muted))))))
            yaw_abs.append(abs(math.degrees(f)))
            sse.append(abs(value*np.exp(1j*(y+a)) - np.exp(1j*f))**2)
        close(row["prediction_sse"], [] if source else sse, f"{task} SSE")
        errors.extend(row["prediction_sse"])
    result = dict(**score(rows), turns=len(yaw_abs), mean_abs_final_deg=float(np.mean(yaw_abs)))
    if not source:
        result.update(mean_prediction_sse=float(np.mean(errors)),
                      changed_gt_1deg=sum(d > 1 for d in action_delta),
                      mean_head_effect_deg=round(float(np.mean(action_delta)), 10))
    return result


def keyed(name: str, run: dict, base: np.ndarray) -> tuple[dict, dict]:
    """Replay each decision with the heads available before that decision."""
    mode, condition = name.split("_")
    require(run["mode"] == mode and run["stress"] == (condition == "shift"), name)
    require(run["bias_deg"] == (BIAS if run["stress"] else dict.fromkeys(TASKS, 0.)), "Bias")
    close(run["base"], columns(base), "Inconsistent source fit")
    order = [(p, t) for p in PHASES[1:] for t in (TASKS[::-1] if p == "return" else TASKS)]
    require([(b["phase"], b["task"]) for b in run["blocks"]] == order, "Block order")
    raw = {p: {} for p in PHASES}
    raw["support"] = {t: run["support"][t]["rows"] for t in TASKS}
    for block in run["blocks"]:
        raw[block["phase"]][block["task"]] = block["rows"]
    heads = {t: np.zeros(8, dtype=complex) for t in TASKS} if mode == "fixed" else {}
    prior = None if mode == "geometry" else base
    results = {p: {} for p in PHASES}
    for t in TASKS:
        key = "*" if mode == "single" else t
        first = raw["support"][t]
        results["support"][t] = check_block(first, t, range(8100, 8105), prior, heads.get(key))
        new = refit(first[:3], base, cache=mode == "cache")
        val = run["support"][t]["validation"]
        before = np.mean([e for r in first[3:] for e in r["prediction_sse"]])
        after = np.mean([abs(1 + correction(y, prior, 870) + correction(y, new)
                             - np.exp(1j*(f-y-a)))**2
                         for r in first[3:] for y, a, f in r["observations"]])
        close([val["before"], val["after"]], [before, after], "Held-out validation")
        accept = mode not in ("geometry", "frozen") and before > THRESHOLD and after < before/2
        if accept:
            heads[key] = new
        require(val["accepted"] == accept and val["allocated"] == len(heads), "Admission")
        results["immediate"][t] = check_block(raw["immediate"][t], t, range(8200, 8206),
                                              prior, heads.get(key))
    require(set(heads) == set(run["slots"]), "Stored heads")
    for key, weights in heads.items():
        close(run["slots"][key], columns(weights), "Head fit")
    for p, start in (("new", 8200), ("return", 8300)):
        for t in TASKS:
            head = heads.get("*" if mode == "single" else t)
            results[p][t] = check_block(raw[p][t], t, range(start, start+6), prior, head)
    totals = {}
    for phase, stats in results.items():
        n = sum(v["turns"] for v in stats.values())
        totals[phase] = dict(**score([r for t in TASKS for r in raw[phase][t]]),
                             turns=n, changed_gt_1deg=sum(v["changed_gt_1deg"] for v in stats.values()),
                             mean_prediction_sse=sum(v["mean_prediction_sse"] * v["turns"]
                                                     for v in stats.values()) / n)
    retained = paired([r for t in TASKS for r in raw["new"][t]],
                      [r for t in TASKS for r in raw["immediate"][t]])
    return dict(totals=totals, by_phase=results, matched_retest_vs_immediate=retained,
                admission={t: run["support"][t]["validation"] for t in TASKS}), raw


def blind(mode: str, runs: list[list[dict]]) -> dict:
    """Check pre/post slot continuity against the original schedule and recompute scores."""
    require(len(runs) == 4, "Four independent streams expected")
    windows = {"initial": [], "novel": [], "revisit": []}
    for seed, stream in enumerate(runs):
        generator = np.random.default_rng([8361, seed])
        timeline = []
        for shift in (0., 11., -10., 0., -10., 11., -10., 0.):
            tasks = list(generator.permutation(TASKS))
            tasks += list(generator.choice(TASKS, int(generator.integers(0, 3))))
            timeline.extend((t, shift) for t in tasks)
        require([(r["task"], r["shift"]) for r in stream] == timeline, "Blind schedule")
        active, slots, pending = 0, 0, False
        for i, row in enumerate(stream):
            require(row["index"] == 9000+100*seed+i and row["before"] == active, "Slot history")
            err, event = row["prediction_sse"], row["action"]
            require(math.isfinite(err) and err >= 0, "Invalid blind error")
            require((event == "keep") == (err < THRESHOLD or mode == "frozen"), "Threshold")
            if event == "admit":
                require(pending and mode in ("ring", "cache", "replace"), "Unconfirmed admission")
                slots += int(mode != "replace")
                active = slots
            elif event == "recall":
                require(mode in ("ring", "cache") and row["after"] != active
                        and 0 <= row["after"] <= slots, "Invalid recall")
                active = row["after"]
            elif event == "update":
                require(mode == "immediate", "Immediate update")
            else:
                require(event in ("keep", "stage"), "Unknown action")
            pending = event == "stage"
            require(row["after"] == active and row["slots"] == slots, "Inconsistent switching")
        seen = set()
        for shift, group in groupby(stream, key=lambda r: r["shift"]):
            category = "initial" if not seen else "revisit" if shift in seen else "novel"
            windows[category].append(list(group))
            seen.add(shift)
    rows = [r for run in runs for r in run]

    def metrics(group: list[dict]) -> dict:
        return dict(**score(group), mean_prediction_sse=float(np.mean([r["prediction_sse"]
                                                                      for r in group])))

    episodes = {}
    for name, chunks in windows.items():
        episodes[name] = dict(first=metrics([g[0] for g in chunks]),
                              second=metrics([g[1] for g in chunks]),
                              later=metrics([r for g in chunks for r in g[2:]]))
    return dict(**metrics(rows), by_seed=[metrics(s) for s in runs],
                by_task={t: metrics([r for r in rows if r["task"] == t]) for t in TASKS},
                events=dict(Counter(r["action"] for r in rows)), windows=episodes,
                final_extra_slots=[s[-1]["slots"] for s in runs])


def aggregate(folder: Path) -> dict:
    """Return only totals, paired effects, audit scope and file digests."""
    files = [folder/f"{k}.json" for k in [*RAW, "deployment"]]
    hashes = {f.name: digest(f) for f in files}
    records = {f.stem: json.loads(f.read_text()) for f in files}
    deploy = records["deployment"]
    require(set(deploy) == {"base", "slots", "bias_deg", "mode"}
            and all(records["grow_shift"][k] == v for k, v in deploy.items()), "Deployment differs")
    source = records["source"]
    source_stats = check_block(source, "letters", range(8000, 8008), None, None, source=True)
    base = refit(source)
    keyed_scores, raw = {}, {}
    for name in KEYED:
        keyed_scores[name], raw[name] = keyed(name, records[name], base)
    comparisons = {}
    for ref in SHIFTED[1:]:
        comparisons[ref] = {}
        for phase in ("new", "return"):
            main, other = raw["grow_shift"][phase], raw[f"{ref}_shift"][phase]
            comparisons[ref][phase] = {t: paired(main[t], other[t]) for t in TASKS}
    blind_scores = {m: blind(m, records[f"blind_{m}"]) for m in BLIND}
    joined = {m: [r for stream in records[f"blind_{m}"] for r in stream] for m in BLIND}
    pairs = {m: paired(joined["ring"], joined[m]) for m in BLIND[1:]}
    require(all(digest(f) == hashes[f.name] for f in files), "Inputs changed during audit")
    return dict(schema=1, sha256=hashes, deployment_matches_grow=True,
                scope=dict(
                    keyed="Applied angle and unit-circle prediction SSE independently checked per turn.",
                    action="Absolute wrapped change in applied degrees when muting the local head on the same inputs.",
                    control="Saved and lost episodes compare separately executed matched starts.",
                    support="First three episodes fit a head, last two validate before activation.",
                    immediate="8200..8205 directly after admission. Reused only for the matched retest.",
                    new="8200..8205 after all admissions. Do not pool with immediate.",
                    return_block="8300..8305 after all admissions, opposite task order.",
                    blind="Episode-mean prediction SSE and route logs only. No raw action stream.",
                    feedback="Final orientations are simulator measurements. Grasping macros are external.",
                    success="Physical outcomes are read from logs, not reintegrated by this audit."),
                source=source_stats, keyed=keyed_scores, grow_vs_control=comparisons,
                blind=blind_scores, blind_ring_vs_control=pairs)


def check_release(result: dict, folder: Path) -> None:
    """Check the reported milestone, including negative controls, without raw observations."""
    require(result["deployment_matches_grow"] and result["schema"] == 1, "Release schema")
    require(set(result["sha256"]) == {f"{x}.json" for x in [*RAW, "deployment"]}, "File list")
    require(result["sha256"]["deployment.json"] == digest(folder/"deployment.json"), "Weights")
    require(result["source"]["success"] == result["source"]["n"] == 8, "Source episodes")
    keyed_scores = result["keyed"]
    for name, expected in zip(KEYED, (24, 24, 24, 12, 6, 6, 24), strict=True):
        item = keyed_scores[name]
        for phase in PHASES:
            stats = item["by_phase"][phase]
            totals = item["totals"][phase]
            n = 5 if phase == "support" else 6
            require(all(stats[t]["n"] == n and stats[t]["turns"] == COUNT[t]*n for t in TASKS),
                    "Task and angle counts")
            for key in ("success", "n", "turns", "changed_gt_1deg"):
                require(sum(v[key] for v in stats.values()) == totals[key], "Keyed total")
            close(totals["mean_prediction_sse"], sum(v["mean_prediction_sse"]*v["turns"]
                                                    for v in stats.values())/totals["turns"], "Keyed SSE")
        require(item["totals"]["new"]["success"] == item["totals"]["return"]["success"]
                == expected, f"Unexpected result for {name}")
    require([t for t in TASKS if keyed_scores["grow_shift"]["admission"][t]["accepted"]]
            == ["stack", "rod", "cube"], "Growth targets")
    require(not any(v["accepted"] for v in keyed_scores["grow_clean"]["admission"].values()),
            "Unexpected clean growth")
    for name, expected in zip(BLIND, (127, 127, 107, 135, 64), strict=True):
        item = result["blind"][name]
        require(item["success"] == expected and item["n"] == sum(item["events"].values()) == 163,
                f"Unexpected blind total for {name}")
        for subset in (item["by_seed"], item["by_task"].values(),
                       [v for win in item["windows"].values() for v in win.values()]):
            require(sum(r["n"] for r in subset) == 163 and sum(r["success"] for r in subset) == expected,
                    "Blind partition")
            close(sum(r["n"]*r["mean_prediction_sse"] for r in subset)/163,
                  item["mean_prediction_sse"], "Blind SSE")
    ring = result["blind"]["ring"]
    old = ring["windows"]["revisit"]
    require(old["first"]["n"] == old["second"]["n"] == 20 and old["first"]["success"] == 0
            and old["second"]["success"] == 20 and ring["events"]["recall"] == 20
            and ring["events"]["admit"] == 8, "Revisit counts")
    require(result["blind_ring_vs_control"]["cache"]["lost"]
            == result["blind_ring_vs_control"]["cache"]["saved"] == 0, "Cache agreement")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    release = args.root / "summary.json"
    count = sum((args.root/f"{name}.json").is_file() for name in RAW)
    if args.verify and not count:
        check_release(json.loads(release.read_text()), args.root)
        print("Published totals and deployment digest checked. Raw logs absent, no replay.")
        return
    require(count == len(RAW), "Need all raw records to generate or fully verify")
    result = aggregate(args.root)
    check_release(result, args.root)
    if args.verify:
        require(result == json.loads(release.read_text()), "Summary or input digests changed")
        print("Full audit passed", release)
    else:
        with release.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print("Created", release)


if __name__ == "__main__":
    main()
