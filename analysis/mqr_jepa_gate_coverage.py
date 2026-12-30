"""Post hoc equal-coverage control on paired Direct and always-correct trajectories."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from math import comb
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_e1_diagnostics import OUT, check, read, sha256_file, save

SOURCE = OUT/"e1_progress_diagnostics.json"


def same_count(gains: list[int], selected: int) -> dict[int, Fraction]:
    """Exact law of net successes from choosing k out of n slots uniformly."""
    if not 0 <= selected <= len(gains) or not set(gains) <= {-1, 0, 1}:
        raise ValueError("Invalid paired outcomes or coverage")
    pos, neg, other = (gains.count(v) for v in (1, -1, 0))
    denom = comb(len(gains), selected)
    ways = Counter()
    for a in range(min(pos, selected)+1):
        for b in range(min(neg, selected-a)+1):
            c = selected-a-b
            if c <= other:
                ways[a-b] += comb(pos, a)*comb(neg, b)*comb(other, c)
    check(sum(ways.values()) == denom, "Wrong combinatorial counts")
    return {k: Fraction(v, denom) for k, v in ways.items()}


def control(rows: list[dict]) -> dict:
    """Condition on the observed slots and per-model per-draw intervention count."""
    cells = defaultdict(list)
    for r in rows:
        check(r["applied"] == (r["always"] if r["admitted"] else r["direct"]), "Not a true selector")
        cells[(r["weight"], r["draw"])].append(r)
    table = {}
    pmf = {0: Fraction(1)}
    for key, group in sorted(cells.items()):
        actual = sum(r["applied"]-r["direct"] for r in group)
        count = sum(int(r["admitted"]) for r in group)
        gains = [r["always"]-r["direct"] for r in group]
        expectation = Fraction(sum(gains)*count, len(gains))
        law = same_count(gains, count)
        check(sum(k*p for k, p in law.items()) == expectation, "Unexpected random expectation")
        new = defaultdict(Fraction)
        for x, p in pmf.items():
            for y, q in law.items():
                new[x+y] += p*q
        pmf = new
        table["-".join(map(str, key))] = dict(n=len(group), admitted=count, always=sum(gains),
                                              actual=actual, expected=float(expectation))
    check(sum(pmf.values()) == 1, "Coverage distribution lost mass")
    result = sum(v["actual"] for v in table.values())
    return dict(cells=table, net=result, expected=float(sum(x*p for x, p in pmf.items())),
                worse_cells=sum(r["actual"] < r["expected"] for r in table.values()),
                random_net={str(k): float(v) for k, v in sorted(pmf.items())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    report = dict(code=sha256_file(Path(__file__)), input=sha256_file(SOURCE),
                  analysis={k: control(v) for k, v in read(SOURCE)["rows"].items()})
    save(OUT/"e1_coverage.json", report, args.verify)
    print("Checked coverage", len(report["analysis"]))
