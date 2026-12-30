"""Reconstruct both endpoint costs, then join the previously executed suffixes."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_revision_evidence as replay
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_response_gate as run


def bounds(residual: np.ndarray, error: np.ndarray, displacement: np.ndarray) -> tuple:
    """Return the two half-square gains without the analytic uncertainty formula."""
    def improvement(x):
        return .5*((x*x).sum(1)-np.square(x+displacement).sum(1))
    return improvement(error-residual), improvement(error+residual)


def rederive(cell, decision: dict) -> dict:
    """Independently check projected effects and unissued proposals before accessing hits."""
    stage = cell.cases["ring"]
    slots = stage["log"]["slots"]
    matrices = stage["arrays"]
    folder = cell.folder/"ring"

    def response(name):
        fields = run.old.load_fields(folder/name, matrices[name], ("response", "weights", "displacement"))
        effect = np.einsum("bdi,bi->bd", fields["response"].astype(float), fields["weights"])
        check(np.allclose(effect, fields["displacement"], atol=1.e-12, rtol=1.e-12), "Incorrect motion")
        return fields["displacement"]

    prefix = cell.visual[:, -1].astype(float)+response("prefix")
    check(digest(prefix) == decision["endpoint"] and slots == decision["slots"], "Wrong first endpoint")
    masks = {n:np.zeros(len(prefix), dtype=bool) for n in (*run.ALTERNATIVES, "nominal", "complement")}
    if not slots:
        check(not decision["arms"], "Decision at a stopped slot")
        return masks
    x = run.old.load_fields(folder/"live", matrices["live"], ("seen", "nominal"))
    raw = x["seen"].astype(float)
    check([digest(v) for v in (raw, x["nominal"])] == decision["inputs"]
          and decision["arms"].keys() == run.ALTERNATIVES.keys(), "Different live proposal")
    observation = raw[:, 0]-prefix[slots]
    e = raw[:, -1]-raw[:, 1]
    for name, label in run.ALTERNATIVES.items():
        d = decision["arms"][name]
        lo, hi = bounds(observation, e, response(label))
        gain = (lo+hi)/2
        accepted = np.minimum(lo, hi) > 0.
        check(np.allclose(gain, d["gain"], atol=1.e-10, rtol=1.e-12)
              and np.allclose(abs(hi-lo)/2, d["uncertainty"], atol=1.e-10, rtol=1.e-12)
              and accepted.tolist() == d["issued"], "Inconsistent endpoint decision")
        masks[name][slots] = accepted
        adjusted = run.old.load_fields(folder/label, matrices[label], ("actions",))["actions"]
        actual = x["nominal"].copy()
        actual[accepted] = adjusted[accepted]
        check(digest(actual) == d["plan"], "Different command request")
        if name == "ring":
            masks["complement"][slots] = ~accepted
            masks["nominal"][slots] = gain > 0.
    return masks


def evaluate_cell(cell, source: dict, masks: dict) -> tuple:
    rows = {key:replay.read_arm(cell, key, key, source) for key in ("direct", "plain")}
    base = rows["never"] = replay.read_arm(cell, "ring", "first_ring", source)
    live = base["stops"] > 25
    check(np.array_equal(live, masks["ring"] | masks["complement"]), "Missing survivors")
    for name, label in run.ALTERNATIVES.items():
        option = replay.read_arm(cell, "ring", label, source)
        rows[name] = replay.select(base, option, masks[name])
        if name == "ring":
            rows["always"] = option
            for alt in ("nominal", "complement"):
                rows[alt] = replay.select(base, option, masks[alt])
        else:
            rows["same_"+name] = replay.select(base, option, masks["ring"])
    summary = {}
    for name, row in rows.items():
        common = run.old.official.replay.common
        compare = common(rows["ring"], row, cell.task)
        if name not in ("direct", "plain"):
            check(all(k == 0 or k >= 26 for k in compare["first"]), "Different first plan")
        summary[name] = dict(hits=row["hits"].tolist(), stops=row["stops"].tolist(),
                             count=int(row["hits"].sum()), delivered=digest(row["sent"]),
                             ring_minus=compare, vs_direct=common(row, rows["direct"], cell.task))
    net = rows["always"]["hits"].astype(int)-base["hits"].astype(int)
    check(not net[~live].any() and int(net[masks["ring"]].sum()) ==
          summary["ring"]["count"]-summary["never"]["count"], "Wrong total")
    return dict(starts=source["starts"], original=cell.name, summary=summary), dict(
        effects=net[live], allowed=int(masks["ring"].sum()))


def evaluate(scope: str, verify: bool) -> None:
    folder = run.OUT/scope
    signature = run.old.receipt(folder, "submitted")
    setup, cells, root = run.source(scope)
    book = read(folder/"submitted.json")
    check(read(folder/"design.json") == setup and run.sha(folder/"design.json") == book["design"]
          and book["cells"].keys() == cells.keys(), "Different submitted decisions")
    choices = {k:rederive(c, book["cells"][k]) for k,c in cells.items()}
    original = replay.history("response", setup["proofs"], root)
    records, effects = {}, {}
    for k, cell in cells.items():
        tag = f"{cell.task}-s{cell.weight}-e0"
        records[tag], effects[tag] = evaluate_cell(cell, original[k], choices[k])
    tasks = sorted({x.task for x in cells.values()})
    seeds = sorted({x.weight for x in cells.values()})
    labels = list(next(iter(records.values()))["summary"])
    table = replay.stats.table(records, tasks, seeds, [0], labels)
    for name in [*tasks, "all"]:
        items = [v for k,v in effects.items() if name == "all" or k.startswith(name+"-")]
        node = table if name == "all" else table["tasks"][name]
        scores = node["counts"] if name == "all" else {k:v["count"] for k,v in node["arms"].items()}
        node["selection"] = dict(live=sum(len(v["effects"]) for v in items),
                                 accepted=sum(v["allowed"] for v in items),
                                 random=replay.distribution(items, scores["ring"]-scores["never"]))
    results = dict(table, submitted=signature, cells=records)
    check(run.old.receipt(folder, "submitted") == signature, "Decisions changed")
    out = folder/"outcomes.json"
    run.save(out, results, verify)
    if verify:
        run.save(out.with_suffix(".verified.json"), dict(record=run.sha(out)), False)
    print("Verified executed continuations", scope, len(records), len(labels))


if __name__ == "__main__":
    args = run.options(__doc__)
    evaluate(args.scope, args.verify)
