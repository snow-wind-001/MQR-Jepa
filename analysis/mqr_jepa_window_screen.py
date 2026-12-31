"""Apply both prespecified gates to three independent residual-model training runs."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import signed, sha
from experiments import mqr_jepa_window_residual as run


def combine(signed_scores: list) -> dict:
    """The same videos recur across weights. Equal seed means, never 1,536 independent items."""
    if len(signed_scores) != 3 or any(set(r) != set(run.MODES) for r in signed_scores):
        raise ValueError("Need all three models and every registered intervention")
    table = {}
    for key in run.MODES:
        table[key] = {}
        for t in ("2","6","10"):
            rows = [item[key][t] for item in signed_scores]
            fields = ("mse","retrieval","rank","ratio","correction")
            values = np.asarray([[row[h] for h in fields] for row in rows])
            check(np.isfinite(values).all() and np.all(values[:,0]>=0)
                  and np.all((values[:,1]>=0)&(values[:,1]<=1)), "Invalid scores")
            table[key][t] = dict(zip(fields, values.mean(0).tolist(), strict=True))
    full, base = [table[k]["10"] for k in ("ring","base")]
    gain = dict(mse=base["mse"]-full["mse"],retrieval=full["retrieval"]-base["retrieval"])
    return dict(advance=all(x>0. for x in gain.values()), gains=gain, scores=table)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    sources, rows, same = [], [], None
    for i in range(3):
        root, _ = run.paths(i,0)
        spec = read(root/"design.json")
        evidence = signed(root/"submitted.json")
        report = signed(root/"audit.json")
        check(spec["seed"]==i and spec["pilot"]==0 and spec["validation"]==512 and spec["steps"]==4096
              and all(sha(ROOT/k)==v for k,v in spec["code"].items())
              and report["source"]==sha(root/"submitted.json") and evidence["design"]==sha(root/"design.json"),
              "Unverified training recipe")
        if same is None:
            same = spec["origin"], spec["code"]
        check((spec["origin"],spec["code"])==same, "Unaligned models")
        sources.append(sha(root/"audit.json"))
        rows.append(report["scores"])
    result = combine(rows)
    file = run.source.OUT/"residual/screen.json"
    run.seal(file, dict(sources=sources, origin=same[0], code=sha(Path(__file__)), **result),args.verify)
    print("Verified three paired screens", len(result["scores"]))


if __name__ == "__main__":
    main()
