"""Independent projected-gain reconstruction and exact shared-prefix branch evaluation."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_temporal_table as stats
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_revision_evidence as run

sha, save = run.sha, run.clips.save
BASE = {"direct": ("direct", "direct"), "always": ("ring", "ring"),
        "never": ("ring", "first_ring"), "sum": ("sum", "sum"), "swap": ("swap", "swap")}
SAME = {"same_off": "ring_off", "same_feedback": "ring_feedback"}


def scores(inputs: tuple, y: np.ndarray, slots: list[int]) -> tuple:
    """Use linear polarization and scalar forecast squared-error improvement."""
    x, p, g, u, revised, grad = (a[slots].astype(np.float64) for a in inputs)
    y = y.astype(np.float64)
    w = np.einsum("ijk,ijk->i", grad, u - revised)
    motion = np.einsum("ij,ij->i", 2*y - p - x, p - x)
    projection = np.einsum("ij,ij->i", g - p, y - p)
    gain = projection**2 - (projection - w)**2
    b = projection + (projection - w)
    check(np.array_equal((gain > 0) & (w > 0), (b > 0) & (w > 0)), "Ambiguous projection")
    return w, motion, b


def controls(cell: run.Cell, record: dict) -> dict:
    x = cell.inputs()
    slots, y, u, updated = cell.observed()
    check(record["slots"] == slots and slots == sorted(set(slots))
          and record["before"] == [digest(t) for t in x], "Substituted prior or slots")
    masks = {k: np.zeros(len(x[0]), bool) for k in ("ring", "motion", "progress", "complement")}
    if not slots:
        check(set(record) == {"slots", "size", "before"}, "Post-terminal gate")
        return masks
    check(digest(y) == record["observation"], "Unmatched arrival")
    w, a, b = scores(x, y, slots)
    for signal, key in ((w, "work"), (a, "motion"), (b, "progress")):
        reference = np.array(record[key])
        check(np.allclose(signal, reference, rtol=1.e-12, atol=1.e-11)
              and np.array_equal(signal > 0, reference > 0), "Inconsistent evidence " + key)
    active = (w > 0) & (a > 0) & (b > 0)
    action = u.copy()
    action[active] = updated[active]
    check(record["accept"] == active.tolist() and digest(action) == record["actions"],
          "Changed second decision")
    masks["ring"][slots] = active
    masks["motion"][slots] = (w > 0) & (a > 0)
    masks["progress"][slots] = (w > 0) & (b > 0)
    masks["complement"][slots] = ~active
    return masks


def random_choice(changes: np.ndarray, accepted: int) -> Counter:
    """Integer counts for the net number of successes in a uniform fixed-size subset."""
    check(changes.ndim == 1 and 0 <= accepted <= len(changes)
          and np.isin(changes, [-1, 0, 1]).all(), "Invalid selection")
    wins, losses, tied = (int(np.sum(changes == i)) for i in (1, -1, 0))
    result = Counter()
    for w in range(min(wins, accepted)+1):
        for l in range(min(losses, accepted-w)+1):
            rest = accepted-w-l
            if rest <= tied:
                result[w-l] += math.comb(wins, w)*math.comb(losses, l)*math.comb(tied, rest)
    check(sum(result.values()) == math.comb(len(changes), accepted), "Missing subsets")
    return result


def distribution(rows: list, value: int) -> dict:
    mass = {0: 1}
    for row in rows:
        counts = random_choice(row["effects"], row["allowed"])
        merged = Counter()
        for a, x in mass.items():
            for b, y in counts.items():
                merged[a+b] += x*y
        mass = merged
    denominator = sum(mass.values())
    tail = sum(x for k, x in mass.items() if k >= value)
    expected = Fraction(sum(k*x for k, x in mass.items()), denominator)
    return dict(mean=float(expected), observed=value, upper_tail=float(Fraction(tail, denominator)),
                numerator=str(tail), denominator=str(denominator))


def select(first: dict, update: dict, mask: np.ndarray) -> dict:
    """Join two executed continuations only if the issued prefix and survivor set agree."""
    stop = first["stops"]
    check(mask.shape == stop.shape and mask.dtype == bool and not mask[stop <= 25].any()
          and np.array_equal(np.minimum(stop, 26), np.minimum(update["stops"], 26))
          and np.array_equal(first["sent"][:, :25], update["sent"][:, :25])
          and np.array_equal(first["hits"][stop <= 25], update["hits"][stop <= 25]),
          "Not a shared physical prefix")
    result = {k: v.copy() for k, v in first.items() if k in ("hits", "sent", "stops")}
    for name in result:
        result[name][mask] = update[name][mask]
    return result


def read_arm(cell: run.Cell, stage: str, name: str, source: dict) -> dict:
    arrays = cell.cases[stage]["arrays"][name]
    item = run.load_fields(cell.folder / stage / name, arrays, ("hits", "stops", "sent"))
    parent = source["summary"][name]
    check(parent["hits"] == item["hits"].tolist() and parent["stops"] == item["stops"].tolist()
          and digest(item["sent"]) == parent["delivered"], "Different original execution")
    return item


def replay(cell: run.Cell, record: dict, source: dict, response: bool) -> tuple:
    masks = controls(cell, record)
    pairs = dict(BASE)
    if response:
        pairs["plain"] = ("plain", "plain")
        plain = "ring_plain"
    else:
        pairs.update(adjoint=("none", "adjoint"), first_adjoint=("none", "first_adjoint"))
        plain = "ring_adjoint"
    data = {key: read_arm(cell, stage, name, source) for key, (stage, name) in pairs.items()}
    late = data["never"]
    live = late["stops"] > 25
    check(np.flatnonzero(live).tolist() == record["slots"], "Missing active slots")
    for key, mask in masks.items():
        data[key] = select(late, data["always"], mask)
    for key, name in dict(SAME, same_plain=plain).items():
        data[key] = select(late, read_arm(cell, "ring", name, source), masks["ring"])
    summary = {}
    for name, v in data.items():
        own = run.official.replay.common(v, data["direct"], cell.task)
        paired = run.official.replay.common(data["ring"], v, cell.task)
        if name not in pairs or name in ("never", "always"):
            check(all(i == 0 or i >= 26 for i in paired["first"]), "Mismatch before replanning")
        summary[name] = dict(count=int(v["hits"].sum()), hits=v["hits"].tolist(),
                             stops=v["stops"].tolist(), vs_direct=own, ring_minus=paired,
                             delivered=digest(v["sent"]))
    effects = data["always"]["hits"].astype(int) - late["hits"].astype(int)
    check(not effects[~live].any(), "Post-terminal success")
    detail = dict(effects=effects[live], allowed=int(masks["ring"].sum()))
    check(summary["ring"]["count"] - summary["never"]["count"] == int(effects[masks["ring"]].sum()),
          "Corrupt selection")
    return dict(starts=source["starts"], summary=summary), detail


def history(method: str, inputs: dict, root: Path) -> dict:
    parent = read(root / "outcomes.json")
    if method in run.DEV:
        check(parent["source"] == inputs["submitted"], "Wrong source")
        return parent["batches"]
    signature = inputs["selection"]
    check(parent["selection"] == signature, "Unmatched aggregate")
    reference = {}
    for task, expected in parent["inputs"].items():
        path = root / ("audit-" + task + ".json")
        check(inputs[task] == sha(path) == expected, "Unmatched audit")
        data = read(path)
        check(data["sources"] == run.official.sources(root, task, signature)
              and data["selection"] == signature, "Stale branches")
        reference.update(data["cells"])
    return reference


def evaluate(name: str, verify: bool) -> None:
    root = run.OUT / name
    lock = run.receipt(root, "submitted")
    book = read(root / "submitted.json")
    inputs, panel, parent = run.panel(name)
    check(book["design"] == sha(root / "design.json")
          and read(root / "design.json") == run.design(name, inputs), "Changed plan")
    method = name.split("_")[0]
    original = history(method, inputs, parent)
    check(set(original) == set(panel) == set(book["cells"]), "Unmatched cells")
    results, choices = {}, {}
    tasks = sorted({x.task for x in panel.values()})
    weights = sorted({x.weight for x in panel.values()})
    draws = sorted({x.draw for x in panel.values()}) if method in run.PUBLIC else [0]
    for key, cell in panel.items():
        # Development tasks have different draw IDs. Align the single draw per task by index.
        group = key if method in run.PUBLIC else f"{cell.task}-s{cell.weight}-e0"
        row, choices[group] = replay(cell, book["cells"][key], original[key], method == "response")
        results[group] = dict(original=key, **row)
    labels = list(next(iter(results.values()))["summary"])
    table = stats.table(results, tasks, weights, draws, labels)
    for task in [*tasks, "all"]:
        keep = [k for k in results if task == "all" or k.startswith(task + "-")]
        view = table if task == "all" else table["tasks"][task]
        totals = table["counts"] if task == "all" else {k: d["count"] for k, d in view["arms"].items()}
        items = [choices[k] for k in keep]
        view["screen"] = dict(eligible=sum(len(x["effects"]) for x in items),
                              allowed=sum(x["allowed"] for x in items),
                              random=distribution(items, totals["ring"] - totals["never"]),
                              post_clamp={k: sum(results[j]["summary"][k]["ring_minus"]["post_clamp"]
                                                 for j in keep) for k in labels})
    check(lock == sha(root / "submitted.json"), "Submission changed")
    path = root / "outcomes.json"
    save(path, dict(submitted=lock, cells=results, **table), verify)
    if verify:
        save(path.with_suffix(".verified.json"), dict(record=sha(path)), False)
    print("Verified evidence", name, len(results), len(labels))


if __name__ == "__main__":
    args = run.options()
    evaluate(args.panel, args.verify)
