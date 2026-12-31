"""Verify primary totals and expose rescue/loss and motor counts by fitted weight."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check,read
from analysis.mqr_jepa_marker_panel import exact
from analysis.mqr_jepa_temporal_counts import sha,signed
from experiments import mqr_jepa_erasure_control as run


def review(rows: dict, name: str) -> dict:
    """Report every method versus the primary ring using its own actual stop time."""
    own,base=rows["rows"][name],rows["rows"]["ring"]
    effects=rows["effects"][name]
    check(len(own)==len(base)==len(effects)>0,"Missing paired row")
    delta=[x["success"]-y["success"] for x,y in zip(own,base,strict=True)]
    check(all((v["first"]>0)==(v["peak"]>0) and (v["first"] or d==0)
              for v,d in zip(effects,delta,strict=True)),"Unexplained success difference")
    return dict(success=sum(r["success"] for r in own),
          first=sum(r["success"] and r["stop"]<=25 for r in own),
          replans=sum(r["stop"]>25 for r in own), steps=sum(r["stop"] for r in own),
          ring_saved=sum(v<0 for v in delta),ring_lost=sum(v>0 for v in delta),
          net_ring=-sum(delta),action_changes=sum(v["peak"]>0 for v in effects),
          differing_requests=sum(v["request_peak"]>0 for v in effects))


def compute(effects: dict, audits: dict) -> dict:
    names=set(run.NAMES)
    check(set(effects["results"])==names,"Missing policy")
    result={w:{k:review(audits[w],k) for k in run.NAMES} for w in audits}
    seeds=list(result)
    for k in run.NAMES:
        data=[result[s][k] for s in seeds]
        total=effects["results"][k]
        check(all(sum(r[field] for r in data)==total[field] for field in ("success","first","replans","steps"))
              and [r["success"] for r in data]==total["weights"],"Disagreement in native totals")
        if k not in effects["contrasts"]:
            continue
        direct=effects["contrasts"][k]
        sgn=-1 if k=="online" else 1
        delta=np.array([[(a["success"]-b["success"])*sgn for a,b in
                         zip(audits[s]["rows"]["ring"],audits[s]["rows"][k],strict=True)] for s in seeds])
        check(exact(delta.sum(0).tolist())==direct["p"] and int((delta>0).sum())==direct["saved"]
              and int((delta<0).sum())==direct["lost"] and delta.sum(1).tolist()==direct["weights"]
              and sum(r["action_changes"] for r in data)==direct["changed"],"Unreconciled pairing")
    return result


def main() -> None:
    args=run.options(aggregate=True)
    folder,_=run.folders(args.pilot)
    table=signed(folder/"effects.json")
    check(table["design"]==sha(folder/"design.json"),"Stale aggregation")
    spec=read(folder/"design.json")
    check(all(sha(ROOT/k)==v for k,v in spec["code"].items()),"Changed protocol")
    audits={}
    for key in sorted(table["receipts"]):
        path=folder/f"audit-{key}.json"
        x=signed(path)
        check(table["receipts"][key]==sha(path) and x["sources"]==table["origins"]
              and all(sha(folder/"plans"/f"s{key}-{k}.json")==v for k,v in x["plans"].items()),
              "Unpaired audit")
        audits[key]=x
    rows=compute(table,audits)
    run.fit.seal(folder/"columns.json",dict(inputs=sha(folder/"effects.json"),reviewer=sha(Path(__file__)),
                 orientation="ring minus each reference, including online",weights=rows),args.verify)
    print("Verified action and hit columns",len(rows),flush=True)


if __name__=="__main__":
    main()
