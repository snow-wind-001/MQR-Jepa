"""Read-only cross-check of both registered auxiliary PushT contrasts against every paired case."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_predictor_current as current
from analysis.mqr_jepa_intact_audit import check, read

study, e1, signs = current.study, current.e1, current.conditional


def coefficients(values: list[int]) -> tuple[int, int]:
    """Coefficient convolution per nonzero source, avoiding grouped multiplicities."""
    counts = {0: 1}
    for d in values:
        if d:
            update = Counter()
            for k, n in counts.items():
                update[k+d] += n
                update[k-d] += n
            counts = update
    size = abs(sum(values))
    return sum(n for k, n in counts.items() if abs(k) >= size), sum(counts.values())


def contrast(rows: list, saved: dict, auxiliary: dict, control: str) -> None:
    """Reject weight permutations even when the aggregate and all pooled signs agree."""
    net, groups, size = Counter(), Counter(), Counter()
    outcomes = []
    for r in rows:
        a = r["arms"]
        x = int(a[study.PRIMARY]["success"])-int(a[control]["success"])
        net[r["weight"]] += x
        groups[r["source"]] += x
        size[r["source"]] += 1
        outcomes.append(x)
    clusters = [[e, groups[e], size[e]] for e in sorted(groups)]
    check(list(sorted(net)) == sorted(study.TRAIN)
          and [-net[w] for w in sorted(net)] == saved["contrast"]["net"]
          and saved["rescued"] == outcomes.count(-1) == auxiliary["harmed"]
          and saved["harmed"] == outcomes.count(1) == auxiliary["rescued"]
          and auxiliary["net"] == sum(outcomes) and auxiliary["clusters"] == clusters,
          "A sign, weight, or occurrence differs between paired tables")
    numerator, denominator = coefficients(list(groups.values()))
    check(str(numerator) == auxiliary["numerator"] and str(denominator) == auxiliary["denominator"]
          and auxiliary["p"] == numerator/denominator, "Different conditional probability")


def verify(group: str, selection: str, auxiliary: str) -> None:
    folder = study.directory(group)
    spec = study.bind(folder, group, selection)
    check(e1.sha256_file(folder/"auxiliary.json") == auxiliary, "Unexpected auxiliary registration")
    design = current.bind(folder, selection, False)
    summary = read(folder/"scores.json")
    isolated = read(folder/"current.json")
    saved = read(folder/"source_signs.json")
    receipts = e1.sha256_file(folder/"receipts.json")
    check(saved["selection"] == summary["selection"] == selection
          and receipts == summary["receipts"] == isolated["prior"]
          and isolated["code"] == design and set(saved["contrasts"]) == set(signs.METHODS),
          "Different inputs or analysis registration")
    for key, value in saved["code"].items():
        target = ROOT/key
        check(e1.sha256_file(target) == value
              and (target == folder/"scores.json" or design["files"].get(key) == value),
              "Different supplemental protocol or code")
    rows = current.audit.verify_grid(summary["rows"], spec)
    reference = summary["summary"]["comparisons"][study.PRIMARY]
    for name, entry in saved["contrasts"].items():
        contrast(rows, reference[name], entry, name)
    controls = defaultdict(dict)
    total = 0
    for row in rows:
        key = f"s{row['weight']}-e{row['draw']}"
        result = isolated["cells"][key]
        candidates = []
        for mode in current.BASE:
            difference = result["effects"][mode]["net"][row["slot"]]
            candidates.append(row["arms"][mode]["success"]-difference)
            controls[mode].setdefault(row["weight"], []).append(difference)
        check(len(set(candidates)) == 1 and candidates[0] in (0, 1), "Independently implied outcomes differ")
        total += candidates[0]
    check(total == isolated["summary"]["successes"], "Lost a current-input occurrence")
    for name, by_weight in controls.items():
        entry = isolated["summary"]["reference_minus_current"][name]
        check([sum(by_weight[w]) for w in sorted(by_weight)] == entry["contrast"]["net"]
              and sum(x.count(-1) for x in by_weight.values()) == entry["below_zero"]
              and sum(x.count(1) for x in by_weight.values()) == entry["above_zero"],
              "Changed current-only contrast orientation")
    print("Verified auxiliary registration and paired weights", group, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("published", "novel"))
    parser.add_argument("--selection", required=True)
    parser.add_argument("--auxiliary", required=True)
    args = parser.parse_args()
    verify(args.group, args.selection, args.auxiliary)
