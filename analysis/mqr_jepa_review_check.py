"""Read-only arithmetic and provenance checks for the independent review of 2026-12-31.

Python >= 3.10, standard library by default. Optional NumPy interval reconstruction.
No training, simulation, downloads or file writes.
Run with python3 -B analysis/mqr_jepa_review_check.py from the project root.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results/mqr_jepa_v4/route_a"
REVIEW = ROOT / "mqr_jepa_independent_review_20261231.md"
SNAPSHOT = "2bd29ce179fad153f273ca5dcccc5ab3b53b1f368c35117d30dc132773974078"
PUSH = BASE / "e1_development/pusht-predictor"
FEEDBACK = PUSH / "joint/feedback/repeat"
TASKS = ("tworoom", "pusht", "reacher", "cube")
WEIGHTS, DRAWS = (0, 42, 3072), (0, 1, 42)


def require(condition: bool, where: object) -> None:
    if not condition:
        raise ValueError(f"Review mismatch at {where}")


def read(path: Path, stamp: str | None = None) -> dict:
    """Demand a matching pinned or parent digest, including for live JSON shards."""
    if stamp is None:
        stamp = json.loads(path.with_suffix(".verified.json").read_bytes())["record"]
    data = path.read_bytes()
    require(sha256(data).hexdigest() == stamp, path)
    return json.loads(data)


def linked(path: Path, parent: str) -> dict:
    require(json.loads(path.with_suffix(".verified.json").read_bytes())["record"] == parent, path)
    return read(path, parent)


def snapshot() -> None:
    """Check the exact reviewed text and its four historical anchors, not just present sidecars."""
    raw = REVIEW.read_bytes()
    require(sha256(raw).hexdigest() == SNAPSHOT, REVIEW)
    anchors = re.findall(r"^\| `([^`]+\.json)` \| `([a-f0-9]{64})` \|$", raw.decode(), re.M)
    require(len(anchors) == len(dict(anchors)) == 4, "section 9")
    for name, stamp in anchors:
        linked(BASE/name, stamp)
    print("Historical anchors", len(anchors))


def exact_p(deltas: list[int]) -> float:
    """Two-sided sign flips. Preserve the magnitude and dependence within each source."""
    counts = Counter({0: 1})
    for d in filter(None, deltas):
        nxt = Counter()
        for n, multiplicity in counts.items():
            nxt[n+d] += multiplicity
            nxt[n-d] += multiplicity
        counts = nxt
    return sum(c for k, c in counts.items() if abs(k) >= abs(sum(deltas)))/counts.total()


def holm(values: dict) -> dict:
    """Adjust exactly the supplied family, preserving ties and missing no comparisons."""
    cap, result = 0., {}
    for i, key in enumerate(sorted(values, key=values.get)):
        require(0. <= values[key] <= 1., key)
        cap = min(1., max(cap, (len(values)-i)*values[key]))
        result[key] = cap
    return result


def marker(backend: str) -> None:
    directory = BASE/"e1_marker"/backend
    table = read(directory/"outcomes.json")
    by_task = {}
    all_hits = Counter()
    deltas = defaultdict(Counter)
    weights = Counter()
    for task, stamp in table["sources"].items():
        cells = linked(directory/f"audit-{task}.json", stamp)["cells"]
        change = Counter()
        require(len(cells) == 9, task)
        for w, seed in product(WEIGHTS, DRAWS):
            item = cells[f"{task}-s{w}-e{seed}"]
            require(item["starts"] == cells[f"{task}-s0-e{seed}"]["starts"], "Paired starts")
            scores = {k: v["hits"] for k, v in item["summary"].items()}
            require(item["task"] == task and len(item["starts"]) == 100 and
                    all(len(v) == 100 and set(v) <= {0, 1} for v in scores.values()), task)
            all_hits.update({k: sum(v) for k, v in scores.items()})
            for i, (source, _) in enumerate(item["starts"]):
                r, d = scores["ring"][i], scores["direct"][i]
                change.update(dict(r=r, d=d, saved=r > d, lost=r < d))
                weights[w] += r-d
                for name, hits in scores.items():
                    deltas[name][task, source] += r-hits[i]
                if backend == "mesa":
                    require(scores["swap"][i] == r, "swapped writes")
        by_task[task] = tuple(change[k] for k in ("d", "r", "saved", "lost"))
    expected = dict(tworoom=(881, 896, 15, 0), pusht=(788, 790, 2, 0),
                    reacher=(575, 580, 9, 4), cube=(900, 900, 0, 0))
    mesa = backend == "mesa"
    require(by_task == (expected if mesa else dict(reacher=(865, 858, 0, 7))), backend)
    require(all_hits == table["counts"] and all_hits["instant"] == (3167 if mesa else 858), "counts")
    if mesa:
        require(all_hits["lag"] == all_hits["uniform"] == 3167, "simple corrections")
    require([weights[w] for w in WEIGHTS] == ([12, 4, 6] if mesa else [-3, -2, -2]), "weights")
    p = {k: exact_p(list(v.values())) for k, v in deltas.items() if k != "ring"}
    require(len(p) == 12 and len(deltas["direct"]) == (1182 if mesa else 294), "sources")
    require(sum(bool(d) for d in deltas["direct"].values()) == table["macro"]["ring_minus_direct"]["nonzero"],
            "Nonzero source clusters")
    require(p["direct"] == (.0009565353393554688 if mesa else .125), "direct p")
    for name, adjusted in holm(p).items():
        a = table["macro"]["ring_minus_"+name]
        require(a["source_p"] == p[name] and a["source_holm"] == adjusted, name)
    print(backend, by_task, "sources", len(deltas["direct"]), "p", p["direct"],
          "Holm", table["macro"]["ring_minus_direct"]["source_holm"])


def feedback() -> None:
    world = FEEDBACK/"world"
    audit = read(world/"audit.json")
    manifest = linked(world/"world.json", audit["source"])
    native = linked(FEEDBACK/"outcomes.json", audit["native"])
    require(set(audit["cells"]) == set(manifest["cells"]) and len(audit["cells"]) == 18, world)
    for w, seed in product(WEIGHTS, DRAWS):
        rows = sorted((r for r in native["records"]["published"]
                       if (r["weight"], r["draw"]) == (w, seed)), key=lambda x: x["slot"])
        require([x["slot"] for x in rows] == list(range(100)), "published grid")
        for variant in ("feedback", "frozen"):
            key = f"s{w}-e{seed}/{variant}"
            live = read(world/(key.replace("/", "-")+".json"), manifest["cells"][key])
            require((live["weight"], live["eval_seed"], live["arm"]) == (w, seed, variant), key)
            require(live["starts"] == [[r["source"], r["start"]] for r in rows], key)
            require(live["success"] == [r["arms"][variant]["success"] for r in rows], key)
            require(live["trace"]["live_steps"] == [r["arms"][variant]["stop"] for r in rows], key)
            cell = audit["cells"][key]
            require(cell["issued"] == live["issued"] and cell["success"] == sum(live["success"])
                    and cell["controls"] == sum(live["trace"]["live_steps"]), key)
    arms = ("direct", "nominal", "late", "frozen", "feedback", "gru", "last")
    for group, n, expected in (("published", 900, [788, 815, 826, 833, 833, 834, 835]),
                               ("novel", 7200, [6379, 6556, 6628, 6666, 6666, 6668, 6667])):
        rows, summary = native["records"][group], native["panels"][group]
        require(len(rows) == len({(r["draw"], r["weight"], r["slot"]) for r in rows}) == n, group)
        hits = [sum(r["arms"][k]["success"] for r in rows) for k in arms]
        require(hits == expected == [summary["counts"][k]["success"] for k in arms], group)
        flips = Counter(r["arms"]["feedback"]["success"]-r["arms"]["frozen"]["success"] for r in rows)
        require(flips[1] == flips[-1] == (0 if n == 900 else 3), group)
        prediction = summary["predictions"]
        for t in ("30", "40", "50"):
            a, b = (prediction[k]["future"][t] for k in ("feedback", "frozen"))
            require(a["covered"] == b["covered"] and a["mse"] > b["mse"], (group, t))
        print("PushT", group, n, hits, "online saved/lost", flips[1], flips[-1])


def latent() -> None:
    table = read(BASE/"lewm_erasure/tworoom/innovation/dev/audit.json")
    expected = dict(frozen_roll=(.261662, 69.), base=(.069115, 89.67), ring=(.058833, 93.33),
                    reset=(.067513, 90.33), no_update=(.058812, 93.33), sum=(.059529, 93.17),
                    parallel=(.059383, 93.17), gru=(.058190, 93.5))
    scores = {}
    for name in expected:
        records = [table["details"][f"s{s}-l10"] for s in range(3)]
        rows = [r["per_source"][name] for r in records]
        require(all(len(x) == 200 for x in rows) and table["rows"] == 200, name)
        x, y = zip(*(entry for batch in rows for entry in batch), strict=True)
        scores[name] = round(mean(x), 6), round(100*mean(y), 2)
        if name in ("base", "ring"):
            require(round(mean(r["scores"][name]["rank"] for r in records), 2) ==
                    (68.64 if name == "base" else 68.63), "rank")
    require(scores == expected, "retrieval")
    print("TwoRoom, 200 shared sources", scores)
    panel = read(BASE/"lewm_push/public/audit.json")["methods"]
    update = read(BASE/"lewm_push/response/public/audit.json")["results"]["original"]["methods"]
    require(panel["original"]["first"] == update["unchanged"]["first"], "original first hits")
    for arm, count in ((panel["original"], 49), (panel["spectrum"], 42), (update["ring"], 48)):
        require(len(arm["first"]) == 50 and sum(0 < i <= 50 for i in arm["first"]) ==
                arm["success"] == count, "LeWM PushT")
    print("LeWM PushT first hits", 49, 42, 48)


def coast_records() -> dict:
    """Check both releases, each source pair and both reported family definitions."""
    base = BASE/"coast_public"
    data = read(base/"both/effects.json")
    table = data["report"]
    names = table["names"]
    require(len(set(names)) == len(names) == 14 and names[:2] == ["direct", "ring"], "Coast policy order")
    p, all_starts = {}, []
    for version in ("e1", "e5"):
        folder = base/version
        evidence = data["inputs"][version]
        controls = linked(folder/"controls.json", evidence["controls"])
        require(controls["parents"] == {k: v for k, v in evidence.items() if k != "controls"},
                "Coast parent records")
        results = table["versions"][version]
        clusters, by_weight = defaultdict(Counter), defaultdict(Counter)
        totals, rescues, losses, starts = Counter(), Counter(), Counter(), []
        require(len(controls["cells"]) == 9, version)
        for w, seed in product(WEIGHTS, DRAWS):
            cell = controls["cells"][f"reacher-s{w}-e{seed}"]
            require(len(cell["starts"]) == 100, version)
            starts.extend(map(tuple, cell["starts"]))
            for (source, _), row, stop, sent, force in zip(*(cell[k] for k in
                    ("starts", "hit", "stop", "issued", "applied")), strict=True):
                for k, x, t, request, motor in zip(names, row, stop, sent, force, strict=True):
                    require(type(x) is bool and 1 <= t <= 50 and (x or t == 50)
                            and min(t, 26) == min(stop[0], 26), "Invalid cohort or stop")
                    d = int(row[1])-int(x)
                    require(not d or (request and motor), "Success changed without changed force")
                    totals[k] += x
                    clusters[k][source] += d
                    by_weight[k][w] += d
                    rescues[k] += d > 0
                    losses[k] += d < 0
        require(starts == starts[:300]*3 and len(set(starts)) == 300 and
                len(clusters["direct"]) == 294 and totals == results["success"], "Coast membership")
        all_starts.append(starts)
        for k in names:
            if k == "ring":
                continue
            pair = results["comparisons"][k]
            p[version, k] = exact_p(list(clusters[k].values()))
            require(pair["p"] == p[version, k] and pair["rescued"] == rescues[k]
                    and pair["lost"] == losses[k] and pair["net"] == rescues[k]-losses[k]
                    and pair["changed_sources"] == sum(bool(d) for d in clusters[k].values())
                    and pair["weights"] == [by_weight[k][w] for w in WEIGHTS], (version, k))
    require(all_starts[0] == all_starts[1] and len(p) == 26, "Different release inputs")
    pooled = holm(p)
    for main in (True, False):
        family = {key: value for key, value in p.items() if (key[1] == "direct") == main}
        for (v, k), adjusted in holm(family).items():
            pair = table["versions"][v]["comparisons"][k]
            require((pair["holm"], pair["pooled_holm"]) == (adjusted, pooled[v, k]), (v, k))
    print("Coast 294 shared sources, pooled Holm", [pooled[v, "direct"] for v in ("e1", "e5")])
    return table


def other_controls() -> None:
    base = BASE/"e1_official"
    panel = read(base/"panel.json", "1e4d00720f18ac4b1284cc0d1718e61a4946af16e90eaf19ece2fadc26e719d6")
    summary = read(base/"summary.json", panel["summary_sha256"])
    name = "outcomes_progress_ring.json"
    record = read(base/name, panel["reports_sha256"][name])
    counts = Counter()
    for task, w, seed in product(TASKS, WEIGHTS, DRAWS):
        rows = []
        for arm in ("direct", "progress_ring"):
            file = f"official-{task}-s{w}-e{seed}-{arm}.json"
            run = read(base/file, summary["file_sha256"][file])
            require(len(run["episode_successes"]) == 100, file)
            rows.append(run["starts"])
            counts[w, arm] += sum(run["episode_successes"])
        require(rows[0] == rows[1], "initial comparison")
    pair = tuple(sum(counts[w, k] for w in WEIGHTS) for k in ("direct", "progress_ring"))
    require(pair == (3144, 3116) and record["summary_sha256"] == panel["summary_sha256"]
            and all(counts[w, "progress_ring"] < counts[w, "direct"] for w in WEIGHTS), "E1")
    root = BASE/"e5_causal/mesa"
    e5 = read(root/"outcomes.json")
    final = Counter()
    for task in TASKS:
        cells = linked(root/f"audit-{task}.json", e5["inputs"][task])["cells"]
        pair = Counter()
        for cell in cells.values():
            for k in ("direct", "ring"):
                h = cell["summary"][k]["hits"]
                require(len(h) == 100, task)
                pair[k] += sum(h)
        require(len(cells) == 9 and pair["direct"] > pair["ring"], task)
        final.update(pair)
    require(final == {"direct": 3281, "ring": 3170}, "E5")
    g = read(BASE/"g1_guarded_pusht/summary.json",
             "beaa661f205b679ee3bf0c7aea7ce1a5dcf5ae082fb6176c3ff5b7a05cd1e305")
    for arm, expected in (("ring", 841), ("sum", 841), ("endpoint", 844)):
        rows = g["records"][f"both_{arm}_vs_plain"]
        require(len(rows) == 900 and sum(x["result"] for x in rows) == expected
                and sum(x["base"] for x in rows) == 836, "Guarded A")
    coast = coast_records()
    hold = read(BASE/"e1_development/coast/confirmation/controls/effects.json")["summary"]
    for v, baseline, score, p, delta in (("e1", 865, 878, .015625, 20), ("e5", 875, 879, .25, 10)):
        r = coast["versions"][v]
        require((r["success"]["direct"], r["success"]["ring"], r["comparisons"]["direct"]["holm"])
                == (baseline, score, p) and coast["primary"] is False, "public coast")
        arms = hold["versions"][v]["arms"]
        require(arms["ring"]["success"]-arms["direct"]["success"] == delta and
                arms["end"]["success"]-arms["direct"]["success"] == delta+(v == "e1"), "coast summary")
    print("E1/E5, Guarded A, coast tables agree")


def transfer() -> None:
    streams = read(PUSH/"motor/lattice/execution/outcomes.json")["streams"]
    for part, sequence, expected in (("validation", "ABCBAC", [1025, 1074, 1212, 1216, 1216, 1212]),
                                     ("replication", "ACBCAB", [982, 1029, 1177, 1188, 1190, 1177])):
        totals = Counter()
        for w in WEIGHTS:
            stages = streams[f"{part}-s{w}-mixed"]["stages"]
            require("".join(s["channel"] for s in stages) == sequence, "stream order")
            for s in stages:
                a = s["arms"]
                require(s["n"] == 100 and a["parallel"]["issued"] == 0, "exponential coordinates")
                totals.update({k: d["won"] for k, d in a.items()})
        hits = [totals[k] for k in ("direct", "late", "lattice", "fixed", "ema", "parallel")]
        require(hits == expected, part)
        print("Motor", sequence, hits)
    images = read(PUSH/"rgb/spatial/content/scores.json")["panels"]["128"]["models"]
    order = ("cls", "cls_ring", "spatial", "spatial_ring", "spatial_free", "spatial_free_ring")
    require(set(images) == {"0", "42", "3072"}, "short training")
    for field in ("z", "h"):
        table = []
        for arm in order:
            rows = [models[arm]["images"][field]["health"]["full"] for models in images.values()]
            table.append((round(mean(v["rank"] for v in rows), 2),
                          round(mean(v["centered_fraction"] for v in rows)*100, 2)))
        if field == "z":
            require(table == [(4.45, 4.67), (4.52, 5.46), (25.49, 99.48), (25.39, 99.42),
                              (48.37, 99.05), (49.58, 99.06)], "short training outputs")
        else:
            require(table == [(4.43, .06), (4.51, .07), (18.34, 98.20), (18.24, 97.94),
                              (46.08, 93.71), (47.04, 94.47)], "pre-projection features")
        print("RGB", field, table)
    video = video_records()
    require(video["windows"] == 351 and video["episodes"] == list(range(80, 136))
            and len(video["by_run"]) == 6, "UR5 clips")
    metrics = {}
    for arm in ("lewm", "ring", "fixed", "sum", "no_world"):
        rows = [run[arm] for run in video["by_run"].values()]
        metrics[arm] = round(mean(r["relative"][-1] for r in rows), 4), round(mean(r["true"] for r in rows)*100, 2)
    require(list(metrics.values()) == [(5.9655, 15.79), (.3815, 50.9), (.3898, 51.68),
                                       (.3719, 52.96), (.3682, 52.45)], "UR5 scores")
    require(round(100*video["action_only"]["sqrt"], 2) == 70.33 and
            [round(z, 4) for z in video["intervals"]["fixed"]["relative"]] == [-.0244, .0094],
            "UR5 action-only/interval")
    print("UR5", metrics)


def video_records() -> dict:
    """Bind the UR5 per-episode table to the submitted predictions and their study design."""
    folder = BASE/"real_pusht/lewm/adapt"
    scores = read(folder/"scores.json")
    audit = linked(folder/"audit.json", scores["audit"])
    sub = linked(folder/"submitted.json", audit["submitted"])
    design = read(folder/"design.json", sub["design"])
    require(design["pilot"] == 0 and design["seeds"] == [0, 1, 2]
            and design["views"] == ["image", "wrist_image"], "UR5 protocol")
    require(set(scores["data"]) == {"hold", "lewm", *design["modes"]}
            and set(scores["by_run"]) == {f"{v}/{j}" for v in design["views"] for j in design["seeds"]},
            "UR5 conditions")
    for key in ("error", "true", "shift", "wrong", "zero"):
        for stream, frozen in zip(scores["data"]["ring"][key], scores["data"]["fixed"][key], strict=True):
            require(len(stream) == len(frozen) == 56 and stream[:4] == frozen[:4], "UR5 first batch")
    return scores


def episode_weights(samples):
    """Map [draws, 14] block indices to weights on 56 episodes shared by every run."""
    import numpy as np

    indices = np.asarray(samples)
    require(indices.ndim == 2 and indices.shape[1] == 14 and indices.dtype.kind in "iu"
            and np.all((indices >= 0) & (indices < 14)), "UR5 block sampling")
    return np.repeat(np.eye(14)[indices].sum(axis=1), 4, axis=1)/56.


def video_intervals(scores: dict) -> None:
    """Recompute the 31 conditional CIs via counts of resampled four-episode blocks."""
    import numpy as np

    def close(a, b, label):
        require(np.shape(a) == np.shape(b) and np.allclose(a, b, rtol=0., atol=1.e-12), label)

    draws = np.random.default_rng(738911).integers(14, size=(10000, 14))
    # Count each episode in a sampled block once per occurrence. The same row of
    # weights applies to both cameras, all three initializations and all methods.
    w = episode_weights(draws)
    by_run = [scores["by_run"][f"{v}/{j}"] for v in ("image", "wrist_image") for j in range(3)]
    samples = {}
    hold = np.asarray(scores["data"]["hold"]["error"])
    require(hold.shape == (6, 56, 5) and np.all(hold > 0), "UR5 normalizers")
    denominator = w @ hold[:, :, 4].T
    for arm, row in scores["data"].items():
        errors = np.asarray(row["error"])
        require(errors.shape == hold.shape and np.all(errors >= 0.), arm)
        ratio = errors.mean(1)/hold.mean(1)
        close(ratio, [r[arm]["relative"] for r in by_run], arm)
        close(ratio.mean(0), scores["average"][arm]["relative"], arm)
        for key in ("true", "wrong", "shift", "zero"):
            choices = np.asarray(row[key])
            require(choices.shape == (6, 56) and np.all((choices >= 0.) & (choices <= 1.)), (key, arm))
            close(choices.mean(1), [r[arm][key] for r in by_run], (arm, key))
            close(choices.mean(), scores["average"][arm][key], (arm, key))
        samples[arm] = {"relative": ((w @ errors[:, :, 4].T)/denominator).mean(1),
                        "true": w @ np.mean(row["true"], axis=0)}
    m = samples["ring"]
    ref = scores["intervals"]
    count = 0

    def check_interval(values, target, name):
        nonlocal count
        close(np.quantile(values, [.025, .975]), target, name)
        count += 1

    for arm, values in samples.items():
        if arm != "ring":
            for key in ("relative", "true"):
                check_interval(m[key]-values[key], ref[arm][key], (arm, key))
    shifted = np.mean(scores["data"]["ring"]["shift"], axis=0)
    check_interval(m["true"]-w @ shifted, ref["wrong_displacement"], "UR5 goal swap")
    for key, values in scores["blind"].items():
        close(np.mean(values), scores["action_only"][key], key)
        check_interval(m["true"]-w @ values, ref["action"][key], ("action", key))
    require(count == 31, "UR5 intervals")
    print("UR5 conditional intervals", count, "online vs fixed", ref["fixed"]["relative"],
          "choice vs smooth in pp", [100*x for x in ref["action"]["sqrt"]])


def reuse() -> None:
    """Pair the dynamic and preallocated streams, then count distinct revisited readers."""
    paths = BASE.parent/"outcome_control"
    def episodes(name: str, stamp: str) -> list[dict]:
        raw = (paths/(name+"_ablation.json.gz")).read_bytes()
        require(sha256(raw).hexdigest() == stamp, name)
        return json.loads(gzip.decompress(raw))["records"]

    source = episodes("source", "cbbf85585be2af69ed13b74499259a9aee5f7004f6cdc61f7f3571a2525f96c3")
    fixed = episodes("capacity", "c254f0b8e2611fd6d3c6b40c995ba02b16b95509035fdca96da3b1d8d155e896")
    same = Counter()
    require(len({x["seed"] for x in fixed}) == len(fixed) == 16, "Capacity seeds")
    for a, b in zip(source, fixed, strict=True):
        require((a["source"], a["seed"]) == (b["source"], b["seed"]), "Capacity inputs")
        for delay in ("16", "64"):
            left = a["delays"][delay]["arms"]["joint"]
            control = b["delays"][delay]["preallocated"]
            require(control["before"] == control["after"] and len(left) == 64, "Fixed capacity")
            for x, y in zip(left, control["rows"], strict=True):
                require(all(x[k] == y[k] for k in ("key", "index", "phase", "actions_sha256", "success")),
                        "Different action history or success")
                same[delay] += 1
    require(same == {"16": 1024, "64": 1024}, "Missing capacity rows")
    archive = read(BASE/"memory_attribution.json", "807b0da275383790fd560e38539e69c4a83cf8c6713b499acd7a1a68ff10009b")
    for name, stamp in archive["input_sha256"].items():
        read(BASE/name, stamp)
    model = archive["neural"]
    rows = list(model["per_seed"].values())
    require(len({r["version"] for r in rows}) == len(rows) == model["distinct_readers"] == 6, "Reader versions")
    require([sum(r[k] for r in rows) for k in ("first_hit", "cleared_first_hit")] == [6, 3], "Initial revisit")
    require([sum(r["inactive"][k] for r in rows) for k in ("n", "kept", "cleared", "rescued", "harmed")]
            == [288, 255, 137, 130, 12], "Frozen revisit")
    require([sum(r["idle_controls"][k]["hits"] for r in rows)
             for k in ("preallocated", "shared", "confirmed_distilled")] == [255, 257, 258], "Alternatives")
    print("Capacity, identical action digests", dict(same), "readers", len(rows), "frozen 255 vs 137")


def intervals() -> None:
    """Recreate stratified and source-paired bootstraps with the published random streams."""
    import numpy as np

    folder = BASE/"e1_marker/mesa"
    table = read(folder/"outcomes.json")
    require((table["seed"], table["resamples"]) == (64213, 10000), "Source bootstrap")
    rng = np.random.default_rng(64213)
    bootstrap = []
    for task in TASKS:
        cells = linked(folder/f"audit-{task}.json", table["sources"][task])["cells"]
        difference, counts = Counter(), Counter()
        for cell in cells.values():
            hit = cell["summary"]
            for (origin, _), r, d in zip(cell["starts"], hit["ring"]["hits"], hit["direct"]["hits"], strict=True):
                difference[origin] += r-d
                counts[origin] += 1
        ids = sorted(counts)
        sample = rng.integers(len(ids), size=(10000, len(ids)))
        totals = [np.array([values[k] for k in ids])[sample].sum(1) for values in (difference, counts)]
        bootstrap.append(totals[0]/totals[1])
    ci = np.quantile(np.mean(bootstrap, axis=0), [.025, .975])
    require(np.allclose(ci, table["macro"]["ring_minus_direct"]["interval"], rtol=0., atol=1.e-13), "E1 CI")
    print("Mesa source CI in pp", (ci*100).tolist())
    report = read(BASE/"lewm_erasure/tworoom/innovation/dev/audit.json")
    sample = np.random.default_rng(275419).integers(0, 200, (10000, 200))
    for k in ("base", "gru", "reset", "no_update"):
        sources = [report["details"][f"s{j}-l10"]["per_source"] for j in range(3)]
        d = np.mean([np.array(r["ring"])-r[k] for r in sources], axis=0)
        ci = np.quantile(d[sample].mean(1), [.025, .975], axis=0).T
        reference = report["panels"]["10"]["contrasts"][k]
        require(np.allclose(ci, reference["interval"], rtol=0., atol=1.e-13) and
                np.allclose(d.mean(0), reference["delta"], rtol=0., atol=1.e-13), "Retrieval CI")
        print("TwoRoom retrieval CI in pp vs", k, (ci[1]*100).tolist())
    video_intervals(video_records())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervals", action="store_true", help="Also rebuild paired intervals with NumPy")
    args = parser.parse_args()
    snapshot()
    for backend in ("mesa", "nvidia"):
        marker(backend)
    feedback()
    latent()
    other_controls()
    transfer()
    reuse()
    if args.intervals:
        intervals()


if __name__ == "__main__":
    main()
