"""Join the live PushT World runs to the signed native commands, slots and first-hit logs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import EVAL, TRAIN, check, digest, read
from experiments import mqr_jepa_feedback_repeat as repeat

sha = repeat.sha
ARMS = ("feedback","frozen")


def sealed(path: Path) -> dict:
    check(read(path.with_suffix(".verified.json"))==dict(record=sha(path)),f"Missing verify for {path}")
    return read(path)


def inspect(item: dict, key: str, arm: str, rows: list[dict], cell: dict, cache: Path) -> dict:
    check(arm in ARMS and item["arm"]==arm and item["task"]=="pusht"
          and item["solver"]=="direct_solver.DirectSolver" and item["n_eval"]==len(rows)==100
          and item["starts"]==cell["origins"]==[[r["source"],r["start"]] for r in rows]
          and all((r["slot"],r["weight"],r["draw"])==(j,item["weight"],item["eval_seed"])
                  for j,r in enumerate(rows)),"World inputs changed")
    log = item["trace"]
    data = repeat.fit.retrieve(cache/key/(arm+".npz"),cell["arms"][arm])
    stop = np.array([v["arms"][arm]["stop"] for v in rows])
    hit = np.array([v["arms"][arm]["success"] for v in rows],bool)
    requests = data["sent"]
    valid = np.arange(1,51)<=stop[:,None]
    check(stop.tolist()==log["live_steps"] and np.array_equal(data["stops"],stop)
          and hit.tolist()==item["success"] and np.array_equal(data["success"],hit)
          and (hit|(stop==50)).all() and not requests[~valid].any()
          and digest(requests)==item["issued"] and
          all(digest(requests[j,:t])==rows[j]["arms"][arm]["issued"] for j,t in enumerate(stop)),
          "Different live command, slot or first hit")
    calls, feedback = log["solver_calls"], log["feedback"]
    check(len(calls)==len(feedback)==2,"Unexpected planning schedule")
    for i,stage in enumerate(("first","second")):
        active = np.flatnonzero(stop>25*i).tolist()
        f = feedback[i]
        check(active==calls[i]["slots"]==f["slots"],"Missing or reactivated slot")
        for k,value in f["data"].items():
            label = k if k in ("path","issued","late","nominal") else arm+"_"+k
            check(value==cell[stage][label],"Different online calculation")
    return dict(n=len(rows),before=int((stop<=25).sum()),success=int(hit.sum()),
                controls=int(stop.sum()),issued=digest(requests),solves=[len(t["slots"]) for t in calls])


def audit(verify: bool) -> None:
    folder,cache = repeat.roots(0)
    root = folder/"world"
    receipts = sealed(folder/"receipts.json")
    native = sealed(folder/"outcomes.json")
    world = sealed(root/"world.json")
    design = read(root/"design.json")
    check(sha(folder/"receipts.json")==native["receipt"]==design["source"]
          and world["design"]==sha(root/"design.json")
          and len(world["cells"])==18 and all(sha(ROOT/p)==h for p,h in design["code"].items()),
          "World provenance changed")
    panel = native["records"]["published"]
    cells, counts = {}, {}
    for w in TRAIN:
        for r in EVAL:
            name = f"s{w}-e{r}"
            key = "published/"+name
            path = folder/"cells"/(key+".json")
            check(receipts["cells"][key]==sha(path),"Mismatched execution job")
            group = sorted((t for t in panel if t["draw"]==r and t["weight"]==w),key=lambda t:t["slot"])
            logs = []
            for arm in ARMS:
                file = root/(name+"-"+arm+".json")
                check(world["cells"][name+"/"+arm]==sha(file),"Changed live log")
                obj = read(file)
                cells[name+"/"+arm] = inspect(obj,key,arm,group,read(path),cache)
                logs.append(obj)
            a,b = logs
            check(a["paired_reset"]==b["paired_reset"] and all(a["trace"][k]==b["trace"][k]
                  for k in ("solver_calls","initial_history_sha256","joint","module_inputs","revision")),
                  "Different nominal solves")
    for arm in ARMS:
        items = [x for k,x in cells.items() if k.endswith("/"+arm)]
        counts[arm] = {k:sum(x[k] for x in items) for k in ("n","before","success","controls")}
        check(counts[arm]["success"]==native["panels"]["published"]["counts"][arm]["success"]
              and counts[arm]["n"]==len(panel)==900,"Wrong full denominator")
    repeat.dev.seal(root/"audit.json",dict(source=sha(root/"world.json"),native=sha(folder/"outcomes.json"),
                    code=sha(Path(__file__)),cells=cells,counts=counts),verify)
    print("Verified live and native PushT records",len(cells),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    audit(parser.parse_args().verify)
