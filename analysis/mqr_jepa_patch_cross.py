"""Match the unmodified and fixed-joint policies across two independent PushT collectors."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_patch_control as patch

old,sha = patch.observer,patch.sha
OUT = patch.OUT/"paired_observer.json"
KEYS = ("weight","draw","slot","source","start")
MATCH = ("success","stop","issued","final_error")
ARMS = ("frozen","fixed_joint","bypass")


def compare(first: list,second: list) -> int:
    """Require one row per original slot including the same physical source."""
    def index(rows):
        data = {tuple(r[k] for k in KEYS):r["arms"] for r in rows}
        check(len(rows)==len(data)>0,"Repeated or empty cell")
        return data
    a,b = index(first),index(second)
    check(a.keys()==b.keys(),"Unpaired episode")
    for key,record in a.items():
        for m in ARMS:
            check(all(record[m][k]==b[key][m][k] for k in MATCH),"Different delivered control "+m)
    return len(first)


def receipts(which) -> tuple:
    prefix = which.OUT
    panel = read(prefix/"receipts.json")
    summary = read(prefix/"outcomes.json")
    signature = "receipts" if which is old else "submissions"
    check(panel["design"]==sha(prefix/"design.json") and summary[signature]==sha(prefix/"receipts.json")
          and len(panel["cells"])==36 and set(summary["records"])==set(patch.physical.PANELS),
          "Missing signed panel")
    detail = {}
    for name,signed in panel["cells"].items():
        path = prefix/"cells"/(name+".json")
        check(signed==sha(path),"Changed cell")
        detail[name] = read(path)
    return detail,summary["records"]


def audit(verify: bool) -> None:
    cells,x = receipts(old)
    current,y = receipts(patch)
    check(cells.keys()==current.keys(),"Cell keys changed")
    for name,a in cells.items():
        b = current[name]
        check(all(a[k]==b[k] for k in ("origins","scale","limit")),"Different starts or units")
        check(all(a["arms"][m]==b["arms"][m] for m in ARMS),"Changed issued plans")
        check(all(a["second"][k]==b["groups"]["off"]["arrays"][k]
                  for k in ("prefix","slots","start","goal","path","commands","cls","goal_cls")),
              "Different native replan inputs")
        check(all(a["prior"]["first_"+k]==b["first"][k]
                  for k in ("start","goal","path","commands","cls","goal_cls")),"First encoding changed")
    panels = {p:compare(x[p],y[p]) for p in patch.physical.PANELS}
    check(set(panels.values())=={1800},"Not all origins checked")
    result = dict(code=sha(Path(__file__)),observer=sha(old.OUT/"outcomes.json"),
                  patch=sha(patch.OUT/"outcomes.json"),arms=list(ARMS),counts=panels)
    patch.clips.save(OUT,result,verify)
    print("Verified shared spatial controls",len(current),sum(panels.values()),len(ARMS),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    audit(parser.parse_args().verify)
