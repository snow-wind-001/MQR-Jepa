"""Confirm whether the previously registered local readouts are the same executed policies."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check, executed, read, EVAL, TRAIN
from analysis import mqr_jepa_local_pairing as previous
from experiments import mqr_jepa_consistency as control
from experiments import mqr_jepa_local_live as local

OLD = "7f2097d486463e9b7bf16e53378163dd3ced3b9247b46d0030f310ba505d118b"
MATCH = dict(always="adaptive",swap="swap",sum="sum",endpoint="endpoint",matched="action_matched",
             action="action_two",second="second",damp="dampen",full="full")


def compare(sha: str) -> dict:
    folder = local.directory("published",None)
    path = control.OUT/"summary_pusht.json"
    check(path.is_file() and (folder/"e1_pairing.json").is_file(),"Both audited public groups are required")
    checked = read(path)
    check(checked["selection"]==sha and len(checked["rows"])==900
          and previous.compare(control.PARENT,OLD)==read(folder/"e1_pairing.json"), "Missing E1 pairing")
    d = control.setup(False)
    check(d==control.panel.selection(control.OUT,sha)["design"],"Registration mismatch")
    old = local.panel.selection(folder,OLD)["design"]
    output = {}
    for w,e,arm in product(TRAIN,EVAL,MATCH):
        key = "consistency_"+arm
        entry = control.name(d,"pusht",w,e,key)
        left = local.validate(folder,OLD,old,w,e,"local_"+MATCH[arm])
        right = control.validate(control.OUT,d,sha,"pusht",w,e,key)
        check(checked["files"][control.OUT.name+"/"+entry]==control.e1.sha256_file(control.OUT/entry),
              "Pair source changed")
        check(all(left[k]==right[k] for k in ("starts","episode_successes","paired_reset","checkpoint",
                  "evaluation_config","action_history")) and
              all(left["trace"][k]==right["trace"][k] for k in ("solver_calls","module_inputs","live_steps",
                  "all_actions_sha256","action_statistics_sha256","initial_history_sha256")) and
              executed(left).tobytes()==executed(right).tobytes(),"Executed plans differ "+entry)
        delta = 0.
        for a,b in zip(left["trace"]["plans"],right["trace"]["plans"],strict=True):
            check(a["nominal_sha256"]==b["nominal_sha256"] and a["visual_sha256"]==b["visual_sha256"],
                  "Nominal inputs differ")
            if "requested" in a:
                delta = float(np.max(np.abs(np.asarray(a["requested"])-b["requested"])))
                check(delta<1.e-8, "Different unbounded request")
        output[entry] = dict(original=left["mode"],commands=sum(left["trace"]["live_steps"]),
                             request_error=delta,issued_sha256=left["trace"]["all_actions_sha256"])
    return dict(new=sha,old=OLD,code=control.e1.sha256_file(Path(__file__)),shared_weight_starts=900,
                summaries=[control.e1.sha256_file(f) for f in (path,folder/"summary.json")],pairs=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection",required=True)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    data = compare(args.selection)
    target = control.OUT/"pusht_local_pairing.json"
    if args.verify or target.exists():
        check(data==read(target),"Pairing drift")
    else:
        control.panel.create(target,data)
    print("Paired repeated local methods",len(data["pairs"]))
