"""Post-hoc PushT diagnostic of the support of the recorded Guarded A pools.

This evaluator intentionally uses simulator outcomes. The reranking method
and official controller never import it. It operates on completed development
logs and does not save a new action, policy or score for deployment.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, executed, read
from analysis.mqr_jepa_intact_guarded import inverse_transform, pool_check
from analysis.mqr_jepa_intact_recovery import initial_states, simulate
from experiments import mqr_jepa_intact_eval as e1


def unique_actions(plans: np.ndarray) -> tuple[list[int], list[int]]:
    """Return first indices and inverse mapping for exact float32 command matches."""
    check(plans.shape[1:] == (25,2) and plans.dtype == np.float32 and np.isfinite(plans).all(),
          "Not a PushT proposal tensor")
    seen = {}
    for j,p in enumerate(plans):
        seen.setdefault(p.tobytes(), j)
    return list(seen.values()), [seen[p.tobytes()] for p in plans]


def run_slot(args: tuple) -> dict:
    init, seed, first, plans, chosen, arms = args
    indices, duplicate = unique_actions(plans)
    outcomes = {k:simulate(init,seed,first,plans[k]) for k in indices}
    all_results = [outcomes[k] for k in duplicate]
    for name,entry in arms.items():
        j = entry["choice"]
        check(digest(plans[j]) == entry["commands"] and
              all_results[j] == (entry["success"],entry["steps"]), f"Deployed outcome changed for {name}")
    check(chosen == arms["baseline"]["choice"], "Wrong original index")
    hits = sum(ok for ok,_ in outcomes.values())
    return {"success":bool(all_results[chosen][0]), "unique_commands":len(indices),
            "total":len(plans), "unique_successes":hits, "mixed":0 < hits < len(indices),
            "all_outcomes_digest":digest(np.asarray(all_results, dtype=np.int16)),
            "commands_digest":digest(plans)}


def tasks(folder: Path, home: Path):
    replay = read(folder/"guarded_replay.json")
    check(replay["scope"] == "guarded_matched_replan_development", "Requires completed development records")
    for f,value in replay["inputs"].items():
        check(e1.sha256_file(folder/f) == value, "Reference changed")
    for name,cell in replay["cells"].items():
        base = read(folder/f"{name}-baseline.json")
        check(base["split"] == "dev" and base["task"] == "pusht" and base["eval_seed"] in (32171,32223)
              and base["n_eval"] == 100 and base["mode"] == "baseline", "Out of diagnostic scope")
        inits = initial_states(base, home)
        sent = executed(base)
        stats = np.asarray(base["trace"]["primitive_mean_scale"])
        with np.load(home/base["cache"],allow_pickle=False) as cache:
            live = [i for i,t in enumerate(base["trace"]["live_steps"]) if t>25]
            check(live == cache["live"].tolist() and len(live) == cell["replanned"], "Different denominator")
            for j,i in enumerate(live):
                log = base["selection"][1]["decisions"][j]
                actions,_,_,_ = pool_check(cache,i,log)
                proposals = inverse_transform(actions,stats)
                arms = {m:e["rows"][str(i)] for m,e in cell["arms"].items()}
                yield name,i,base["starts"][i],(inits[i],base["eval_seed"]+i,sent[:25,i],proposals,
                                                log["winner"],arms)


def report(root: Path, home: Path, workers: int) -> dict:
    files, table = {}, {}
    seen = set()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for label in ("dev1","check3"):
            folder = root/("guarded-pusht-"+label)
            files[label] = e1.sha256_file(folder/"guarded_replay.json")
            entries = list(tasks(folder,home))
            pending = [executor.submit(run_slot,data) for _,_,_,data in entries]
            rows = {}
            for (name,i,start,_), job in zip(entries,pending):
                record = job.result()
                record.update(start=start, new_trajectory=start[0] not in seen)
                rows.setdefault(name,{})[str(i)] = record
            summary = {}
            for name, records in rows.items():
                base = read(folder/(name+"-baseline.json"))
                seen.update(k for k,t in base["starts"])
                summary[name] = {}
                for tag,group in [("full",list(records.values())),
                                  ("new",[e for e in records.values() if e["new_trajectory"]])]:
                    summary[name][tag] = {
                        "replanned":len(group), "original_failures":sum(not e["success"] for e in group),
                        "unique_proposals":sum(e["unique_commands"] for e in group),
                        "failures_with_successful_candidate":sum(not e["success"] and e["mixed"] for e in group),
                        "all_succeed":sum(e["unique_successes"] == e["unique_commands"] for e in group),
                        "all_fail":sum(e["unique_successes"] == 0 for e in group),
                        "mixed":sum(e["mixed"] for e in group)}
                print(name,summary[name]["full"],flush=True)
            table[label] = {"summary":summary, "slots":rows}
    return {"scope":"post_hoc_support_only", "panels":table,"inputs":files,
            "sources":{p.name:e1.sha256_file(p) for p in [Path(__file__),ROOT/"analysis/mqr_jepa_intact_guarded.py",
                                                          ROOT/"analysis/mqr_jepa_intact_recovery.py"]}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--home",type=Path,default=e1.DEFAULT_HOME)
    p.add_argument("--workers",type=int,default=4,choices=range(1,9))
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    out = args.root/"guarded_opportunity.json"
    result = report(args.root,args.home,args.workers)
    if args.verify or out.exists():
        check(read(out) == result, "Opportunity replay changed")
    else:
        e1.write_json(out,result)


if __name__ == "__main__":
    main()
