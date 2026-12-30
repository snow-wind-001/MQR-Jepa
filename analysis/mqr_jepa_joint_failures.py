"""Retrospective decomposition of audited E1 PushT development endpoints only."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_joint_control as joint

PARENT = "6fa7cb0ec974761555c3a0f9c8196b15cceac05d6d039be845406eb01094f443"
ISSUED = "0c5566a44c6bcde8e60f5b6283e07f3e315b8e75dbbcb4bdfe91d006878485d2"
FILE = joint.OUT/"failures.json"


def verify_source() -> dict:
    for name, signature in (("outcomes",PARENT),("receipts",ISSUED)):
        path = joint.OUT/(name+".json")
        check(joint.sha(path) == signature and
              read(path.with_suffix(".verified.json")) == dict(record=signature), "Unverified endpoints")
    data = read(joint.OUT/"outcomes.json")
    check(data["receipt"] == ISSUED and set(data["records"]) == {"validation","replication"},
          "Mismatched source")
    return data["records"]


def split(errors: np.ndarray, wins: np.ndarray, stop: np.ndarray) -> dict:
    """Disjoint final failure counts for the original combined 4D norm and yaw criterion."""
    check(errors.shape == (wins.size,3) and stop.shape == wins.shape and np.isfinite(errors).all()
          and (errors>=0.).all() and wins.dtype == bool and (stop>=1).all() and (stop<=50).all()
          and (stop[~wins] == 50).all(), "Invalid terminal observation")
    hand,block,angle = errors.T
    xy = hand**2+block**2 < 20**2
    yaw = angle < np.pi/9
    check(np.array_equal(wins,xy & yaw), "Terminal condition mismatch")
    lost = ~wins
    failures = dict(position_only=int((~xy & yaw).sum()), angle_only=int((xy & ~yaw).sum()),
                    both=int((~xy & ~yaw).sum()))
    check(sum(failures.values()) == int(lost.sum()), "Incomplete loss attribution")
    enter = stop>25
    return dict(total=int(wins.size),early=int((wins & ~enter).sum()),replan=int(enter.sum()),
                late=int((wins & enter).sum()),success=int(wins.sum()),fail=int(lost.sum()),
                failures=failures, hand_inside=int((lost & (hand<20)).sum()),
                block_inside=int((lost & (block<20)).sum()),
                block_and_yaw_inside=int((lost & (block<20) & yaw).sum()),
                neither_inside=int((lost & (hand>=20) & (block>=20)).sum()),
                median=np.median(errors[lost],axis=0).tolist() if lost.any() else None)


def panels(records: dict) -> dict:
    answer, seen = {}, set()
    for panel,group in records.items():
        rows = sorted(group,key=lambda r:(r["weight"],r["source"]))
        sources = [r["source"] for r in rows[:600]]
        check(len(rows) == 1800 and len(set(sources)) == 600 and not seen.intersection(sources)
              and [(r["weight"],r["source"]) for r in rows] == [(w,s) for w in TRAIN for s in sources]
              and all(r["arms"].keys()==joint.ARMS.keys() for r in rows), "Unequal source sets")
        seen.update(sources)
        check(all(len({(rows[j+i*600]["start"],rows[j+i*600]["slot"],
                        rows[j+i*600]["draw"]) for i in range(3)}) == 1 for j in range(600)),
              "Different resets for the same source")
        rates, outcomes = {}, {}
        for k in joint.ARMS:
            cases = [r["arms"][k] for r in rows]
            won = np.array([x["success"] for x in cases],dtype=bool)
            stops = np.array([x["stop"] for x in cases])
            err = np.array([x["final_error"] for x in cases])
            info = split(err,won,stops)
            info["weights_per_source"] = np.bincount(won.reshape(3,600).sum(0),minlength=4).tolist()
            by_start = np.array([r["start"] for r in rows])
            info["by_history"] = {name:split(err[m],won[m],stops[m])
                                  for name,m in (("short",by_start<5),("full",by_start>=5))}
            rates[k], outcomes[k] = info,won
        for r in rows:
            a,b = (r["arms"][k] for k in ("joint","joint_only"))
            check((a["stop"]>25 and b["stop"]>25 or a==b or
                   (a["stop"]==b["stop"]<=25 and a["issued"]==b["issued"])) and
                  (b["first_to_primary"]==0 or b["first_to_primary"]>25), "Different prefixes")
        answer[panel] = dict(methods=rates, all_failed=int((~np.stack(list(outcomes.values())).any(0)).sum()),
                             saved_by_late=int((outcomes["joint"] & ~outcomes["joint_only"]).sum()),
                             lost_by_late=int((~outcomes["joint"] & outcomes["joint_only"]).sum()))
    return answer


def main(verify: bool) -> None:
    report = dict(source=PARENT,receipt=ISSUED,code=joint.sha(Path(__file__)),panels=panels(verify_source()))
    joint.clips.save(FILE,report,verify)
    if verify:
        joint.clips.save(FILE.with_suffix(".verified.json"),dict(record=joint.sha(FILE)),False)
    print("Verified PushT terminal decomposition",len(report["panels"]),len(joint.ARMS))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    main(cli.parse_args().verify)
