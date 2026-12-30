"""Auxiliary exact paired signs on source clusters, conditional on the fixed released weights."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import groupby
from math import comb
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_predictor_confirmation as audit
from analysis.mqr_jepa_intact_audit import check, read

study, e1 = audit.study, audit.e1
PROTOCOL = ROOT/"analysis/mqr_jepa_predictor_source_signs_protocol.md"
METHODS = ("frozen", "multi_ring_reset","multi_ring_swap","multi_last","multi_gru",
           "multi_commuting","multi_linear")


def flips(values: list[int]) -> dict:
    """Enumerate exact multiplicities grouped by equal integer magnitudes."""
    if not values or not all(isinstance(t,int) and not isinstance(t,bool) for t in values):
        raise ValueError("Need integer net wins for all independent source groups")
    counts = Counter(abs(t) for t in values if t)
    dist = {0:1}
    for magnitude, n in sorted(counts.items()):
        new = Counter()
        ways = [((2*j-n)*magnitude,comb(n,j)) for j in range(n+1)]
        for current, size in dist.items():
            for step, multiplicity in ways:
                new[current+step] += size*multiplicity
        dist = new
    observed = sum(values)
    total = 1 << sum(counts.values())
    extreme = sum(n for score,n in dist.items() if abs(score) >= abs(observed))
    check(sum(dist.values()) == total and 0 < extreme <= total, "Incorrect probability mass")
    return dict(origins=len(values),net=observed,wins=sum(t > 0 for t in values),
                losses=sum(t < 0 for t in values),ties=values.count(0),
                counts={str(k):v for k,v in sorted(Counter(values).items())},
                numerator=str(extreme),denominator=str(total),p=extreme/total)


def effects(rows: list, name: str, saved: dict) -> dict:
    by_id = sorted(rows,key=lambda r:r["source"])
    clusters = []
    rescue = harm = 0
    for origin, cases in groupby(by_id,key=lambda r:r["source"]):
        data = list(cases)
        delta = [int(r["arms"][study.PRIMARY]["success"])-int(r["arms"][name]["success"]) for r in data]
        check(len(data) % 3 == 0 and set(r["weight"] for r in data) == set(study.TRAIN),
              "Missing source pairing")
        rescue += delta.count(1)
        harm += delta.count(-1)
        clusters.append((origin,sum(delta),len(delta)))
    # The stored reference is multi_ring. The orientation here is multi_ring minus control.
    ref = saved["contrast"]
    result = flips([x[1] for x in clusters])
    check(len(clusters) == ref["origins"] and result["net"] == -sum(ref["net"])
          and (rescue,harm) == (saved["harmed"],saved["rescued"])
          and abs(float(np.mean([s/n for _,s,n in clusters]))+ref["source_mean"]) < 1.e-12,
          "Different sign convention or denominator")
    return dict(**result,rescued=rescue,harmed=harm,clusters=[list(x) for x in clusters])


def run(group: str, lock: str, verify: bool) -> None:
    path = study.directory(group)
    spec = study.bind(path,group,lock)
    item = read(path/"scores.json")
    check(item["selection"] == lock and item["receipts"] == e1.sha256_file(path/"receipts.json"),
          "Different primary analysis")
    rows = audit.verify_grid(item["rows"],spec)
    saved = item["summary"]["comparisons"][study.PRIMARY]
    output = {k:effects(rows,k,saved[k]) for k in METHODS}
    family = {k:v["p"] for k,v in output.items() if k != "frozen"}
    files = (Path(__file__),PROTOCOL,ROOT/"test_mqr_jepa_predictor_source_signs.py",path/"scores.json")
    code = {str(f.relative_to(ROOT)):e1.sha256_file(f) for f in files}
    study.clips.save(path/"source_signs.json",dict(code=code,selection=lock,contrasts=output,
                                                    structural_holm=audit.holm(family)),verify)
    print("Verified source sign diagnostics",group,len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=("published","novel"))
    parser.add_argument("--selection",required=True)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    run(args.group,args.selection,args.verify)
