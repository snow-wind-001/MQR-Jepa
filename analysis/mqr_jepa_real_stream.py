"""Audit first-use readout recovery and losses on every switched-camera stream."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import check,read,TRAIN
from experiments.mqr_jepa_intact_eval import sha256_file, write_json
from experiments.mqr_jepa_real_stream_reuse import SCHEDULES,lengths

RESULTS = ROOT/"analysis/results/mqr_jepa_v4/route_a"


def route(rows: list[dict], phases: np.ndarray, name: str) -> dict:
    events, activations, captured = [],[],{}
    decisions = [r["routers"][name] for r in rows]
    previous = 0
    visits = {}
    onsets = set((np.flatnonzero(np.diff(phases))+1).tolist())
    costs = []
    previous_correct = True
    switched, wrongful, delayed, unmatched = [],[],[],[]
    gate = []
    for i,t in enumerate(decisions):
        j = t["index"]
        check(t["previous_index"]==previous and j<t["slots"]<=4,"Invalid active slot")
        check(len(t["counts"])==len(t["states"])<=4,"Bad checkpoint count")
        if i:
            prior = decisions[i-1]
            check(prior["states"][j]==t["before"] and prior["counts"][j]==t["old_count"],
                  "Slot changed before prediction")
            for k,h in enumerate(prior["states"]):
                if k!=j or t["novel"]:
                    check(t["states"][k]==h and t["counts"][k]==prior["counts"][k],"Dormant update")
                else:
                    check(t["counts"][k]==prior["counts"][k]+1, "Missing observation")
        evidence = t["admission"]
        if evidence is not None:
            a,b = (np.asarray(evidence[k]) for k in ("incumbent","shadow"))
            check(a.shape==b.shape==(3,3) and np.isfinite(a).all() and np.isfinite(b).all(), "Bad shadow")
            ok = bool(b[:,2].mean()<=.95*a[:,2].mean() and (b[:,2]<a[:,2]).sum()>=2
                      and (b[:,:2].mean(0)<=a[:,:2].mean(0)).all())
            check(evidence["accepted"]==ok, "Bad admission")
            if ok:
                activations.append(i)
                check(t["counts"][-1]==4, "Need one init and three subsequent episodes")
        check(len(t["states"])==t["slots"]+int(bool(evidence and evidence["accepted"])), "Unverified growth")
        # Bind the slot to the camera of its first training episode for scoring only.
        if i==0:
            captured[0] = rows[i]["camera_for_scoring"]
        if evidence and evidence["accepted"]:
            captured[len(t["states"])-1] = rows[i-3]["camera_for_scoring"]
        correct = captured[j]==rows[i]["camera_for_scoring"]
        if i>=8:
            if not correct:
                unmatched.append(i)
            if j!=previous:
                switched.append(i)
                if i not in onsets:
                    if previous_correct or not correct:
                        wrongful.append(i)
                    else:
                        delayed.append(i)
            costs.append(t["bytes_after"])
            if t["history_enabled"]:
                gate.append(i)
        if i in onsets and phases[i]>=2:
            last = visits.get(j)
            recovered = bool(j!=previous and last is not None and last<i-1 and
                             phases[last] < phases[i]-1 and rows[last]["camera_for_scoring"]==rows[i]["camera_for_scoring"]
                             and decisions[last]["states"][j]==t["before"] and correct)
            events.append({"episode":i,"correct":correct,"recovered":recovered,"last_trained":last,
                           "slot":j,"snapshot":t["before"], "changed_slot":j!=previous})
        if not t["novel"]:
            visits[j] = i
        previous,previous_correct = j,correct
    check(len(events)==6 and len(costs)==96,"Incomplete scoring")
    return {"revisits":events,"restored":sum(int(x["recovered"]) for x in events),
            "cold_updates":activations,"switches":switched,"wrongful":wrongful,"delayed":delayed,
            "mismatch":unmatched,"history_on":gate,"mean_bytes":float(np.mean(costs)),"max_bytes":max(costs)}


def group(root: Path, folder: Path, schedule: int) -> dict:
    sequences = lengths(schedule)
    phases = np.repeat(np.arange(8),sequences)
    first = np.cumsum(sequences)[1:-1]
    records, hashes, all_scores = {},{},[]
    for seed in TRAIN:
        for side in (0,1):
            path = folder/f"first{side}-s{seed}.json"
            record = read(path)
            hashes[str(path.relative_to(root))] = sha256_file(path)
            check(all(sha256_file(ROOT/p)==h for p,h in record["sources"].items()),"Changed implementation")
            check(record["seed"]==seed and record["first_view"]==side and tuple(record["lengths"])==sequences,
                  "Wrong schedule")
            if "prior_sha256" in record:
                source = "real_stream_scaled" if "schedule" in record else "real_stream"
                check(sha256_file(root/source/path.name)==record["prior_sha256"], "Different reference record")
            rows = record["per_episode"]
            check(len(rows)==104, "Incomplete stream")
            routes = {m:route(rows,phases,m) for m in rows[0]["routers"]}
            for i,row in enumerate(rows):
                check(row["episode"]==i and row["camera_for_scoring"]==(phases[i]+side)%2
                      and row["first_only_replay"]==(i in first), "Temporal mismatch")
                scores = row["scores"]
                active = "ring" if row["routers"]["joint"]["history_enabled"] else "recent"
                check(scores["selected"]==scores[active]==scores["reserved"],"Incorrect gated output")
                check(scores["carry"]==scores["selected"] or
                      row["routers"]["joint"]["index"]!=row["routers"]["joint"]["previous_index"],
                      "Unexpected carry comparison")
                check(all(len(v["mse"])==len(v["retrieval"])==3 and np.isfinite(v["mse"]).all()
                          and min(v["mse"])>=0 and min(v["retrieval"])>=0 and max(v["retrieval"])<=1
                          for v in scores.values()),"Invalid score")
            records[path.stem] = routes
            all_scores.append([r["scores"] for r in rows])
    counts = {}
    for mode in next(iter(records.values())):
        stats = [row[mode] for row in records.values()]
        counts[mode] = {k:sum(len(v[k]) for v in stats)
                        for k in ("cold_updates","wrongful","delayed","mismatch","history_on","switches")}
        counts[mode].update(recovered=sum(v["restored"] for v in stats),possible=36,
                            mean_bytes=float(np.mean([v["mean_bytes"] for v in stats])),
                            max_bytes=max(v["max_bytes"] for v in stats))
    result = {}
    for label, indices in (("scored",np.arange(8,104)),("return",first)):
        by_model = {}
        for m in all_scores[0][0]:
            values = {metric:np.asarray([[seq[i][m][metric] for i in indices] for seq in all_scores])
                      for metric in ("mse","retrieval")}
            table = {metric:data.mean((0,1)).tolist() for metric,data in values.items()}
            table["per_stream_mse_25"] = values["mse"][:,:,2].mean(1).tolist()
            if label=="return":
                table["all_return_mse_25"] = values["mse"][:,:,2].tolist()
            by_model[m] = table
        result[label] = by_model
    return {"lengths":list(sequences),"inputs":hashes,"counts":counts,"per_stream":records,**result}


def audit(root: Path) -> dict:
    groups = {"baseline":group(root,root/"real_stream",0),
              "scaled":group(root,root/"real_stream_scaled",0)}
    for k in SCHEDULES:
        groups[f"reuse_{k}"] = group(root,root/"real_stream_reuse"/f"schedule-{k}",k)
    return {"sources":sha256_file(Path(__file__)), "data":"same 104 episodes, first eight excluded",
            "groups":groups}


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=RESULTS)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    table = audit(args.root)
    path = args.root/"real_stream_summary.json"
    if path.exists() or args.verify:
        check(table==read(path),"Stream summary differs")
    else:
        write_json(path,table)
    for key,g in table["groups"].items():
        print(key,g["counts"]["joint"])
        for window in ("scored","return"):
            print(window,{k:round(g[window][k]["mse"][2],6) for k in
                          ("selected","pooled","reset_on_switch","carry","clear","image","error","oracle")})


if __name__=="__main__":
    main()
