"""Post-hoc attribution of switched-camera reuses via the training ledger."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_real_stream import RESULTS
from experiments.mqr_jepa_intact_eval import sha256_file, write_json


def classify(stream: dict, audit: dict) -> dict:
    """Count actual writes including the four episodes of any approved shadow."""
    rows = stream["per_episode"]
    labels = [r["camera_for_scoring"] for r in rows]
    phases = np.repeat(np.arange(8),stream["lengths"])
    dates = set(np.cumsum(stream["lengths"])[1:-1])
    writes = {0:[]}
    mismatch = Counter()
    events = []
    for i,row in enumerate(rows):
        trace = row["routers"]["joint"]
        slot = trace["index"]
        past = writes[slot]
        check(len(past)==trace["old_count"],"Update ledger disagrees with slot count")
        if i>=8:
            cameras = [labels[t] for t in past]
            majority = Counter(cameras).most_common()
            vote = cameras[-1] if len(majority)>1 and majority[0][1]==majority[1][1] else majority[0][0]
            for rule,value in (("initial",cameras[0]),("latest",cameras[-1]),("majority",vote)):
                mismatch[rule] += int(value!=labels[i])
        if i in dates:
            last = past[-1]
            switched = slot!=trace["previous_index"]
            awake = any(rows[j]["routers"]["joint"]["index"]==slot for j in range(i)
                        if phases[j]==phases[i]-1)
            identical = rows[last]["routers"]["joint"]["states"][slot]==trace["before"]
            check(identical,"Stored parameters changed before the first prediction")
            version = bool(switched and phases[last]<phases[i]-1 and labels[last]==labels[i])
            pure = version and all(labels[t]==labels[i] for t in past)
            strict = pure and not awake
            mse = {k:row["scores"][k]["mse"][2] for k in
                   ("selected","carry","clear","pooled","reset_on_switch","image","recent","ring","sum")}
            events.append({"episode":i,"last_update":last,"slot":slot,"pure":pure,"same_last":version,
                           "never_selected_in_gap":strict,"switched":switched,"snapshot":trace["before"],
                           "mse_25":mse})
        if not trace["novel"]:
            writes[slot].append(i)
        if trace["admission"] and trace["admission"]["accepted"]:
            writes[len(writes)] = list(range(i-3,i+1))
        check([len(writes[j]) for j in range(len(writes))]==trace["counts"],"Candidate write reconstruction")
    check(len(events)==6 and mismatch["initial"]==len(audit["mismatch"]), "Reference mismatch")
    check(sum(e["pure"] for e in events)==audit["restored"],"Primary vs independent pure count diverged")
    return {"events":events,"mismatch":dict(mismatch)}


def collect(root: Path) -> dict:
    path = root/"real_stream_summary.json"
    source = read(path)
    panels = {}
    for name,group in source["groups"].items():
        if not name.startswith("reuse_"):
            continue
        cells = {}
        for key,h in group["inputs"].items():
            check(sha256_file(root/key)==h, "Changed stream")
            short = Path(key).stem
            cells[short] = classify(read(root/key),group["per_stream"][short]["joint"])
        cases = [e for row in cells.values() for e in row["events"]]
        selected = [e for e in cases if e["same_last"]]
        counts = {k:sum(e[k] for e in cases) for k in ("pure","same_last","never_selected_in_gap","switched")}
        counts.update(total=len(cases),mixed=counts["same_last"]-counts["pure"])
        rates = {k:sum(row["mismatch"][k] for row in cells.values()) for k in ("initial","latest","majority")}
        wins = {k:sum(e["mse_25"]["selected"]<e["mse_25"][k] for e in selected)
                for k in ("carry","clear","pooled")}
        panels[name] = {"counts":counts,"mismatches":rates,"better_in_recovered_versions":wins,"cells":cells}
    return {"summary_sha256":sha256_file(path),"script":sha256_file(Path(__file__)), "panels":panels}


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=RESULTS)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    output=collect(args.root)
    path = args.root/"real_stream_sensitivity.json"
    if path.exists() or args.verify:
        check(read(path)==output,"Different sensitivity analysis")
    else:
        write_json(path,output)
    for k,data in output["panels"].items():
        print(k,data["counts"],data["mismatches"],data["better_in_recovered_versions"])


if __name__=="__main__":
    main()
