"""Audit Guarded A calls and evaluate re-ranking on identical development proposals."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, executed, read, source_facts
from analysis.mqr_jepa_intact_recovery import initial_states, simulate
from analysis.mqr_jepa_intact_replan import axis
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_guarded as runner
from experiments import mqr_jepa_intact_reset as reset
from mqr.jepa.intact_guarded import MODES, scores


PANELS = {
    "guarded-pusht-smoke": (12, (3072,), (32171,)),
    "guarded-pusht-dev1": (100, (3072,), (32171,)),
    "guarded-pusht-check3": (100, e1.TRAINING_SEEDS, (32223,)),
    "guarded-pusht-check4": (100, e1.TRAINING_SEEDS, (32261, 32263, 32267)),
}


def inverse_transform(blocks: np.ndarray, stats: np.ndarray) -> np.ndarray:
    """Reproduce StandardScaler's two in-place fp32 roundings."""
    result = blocks.reshape(*blocks.shape[:-2], 25, -1).copy()
    result *= stats[1]
    result += stats[0]
    return result


def validate(row: dict, facts: dict, home: Path) -> None:
    t = row["trace"]
    reset.validate(row)
    check(row["task"] == "pusht" and row["split"] == "dev" and row["actuator"] == "nominal"
          and row["eval_seed"] not in e1.CANONICAL_SEEDS, "Unregistered data")
    check(row["source"] == runner.source_hashes(), "Collector source changed")
    check(row["sdpa"]["effective_policy"] == "math_only" and row["physical_gpu_uuid"].startswith("GPU-")
          and row["action_history"]["mode"] == "expert_continuation"
          and not row["action_history"]["target_action_visible"]
          and not row["action_history"]["current_dataset_row_action_used"], "Not the released history")
    for key, value in facts.items():
        check(value == row.get(key, t.get(key)), "Unexpected "+key)
    scr = row["source"]
    for path, value in row["runtime_source"].items():
        check(value == scr["guarded" if path=="abcd_solvers.py" else path], "Upstream source changed")
    manifest = read(home/"meta/e1_MANIFEST.json")
    pack, = [r for r in manifest["training_seeds"] if r["seed"] == row["train_seed"]]
    model, = [r for r in pack["shards"] if r["task"] == row["task"]]
    check(row["checkpoint"]["sha256"] == model["sha256"], "Wrong checkpoint")
    cfg = row["evaluation_config"]
    solver = cfg["solver"]
    check(row["contract"]["inference_mode"] == "guarded_a" and row["contract"]["protocol"] == "official" and
          row["contract"]["global_best_preserved"] == row["contract"]["direct_reference_preserved"] == "true" and
          solver["_target_"] == "abcd_solvers.GuardedCEMSolver" and solver["batch_size"] == 1
          and solver["seed"] == row["eval_seed"] and cfg["seed"] == row["eval_seed"]
          and cfg["eval"]["eval_budget"] == 50 and cfg["eval"]["goal_offset_steps"] == 25
          and cfg["plan_config"] == {"action_block":5, "receding_horizon":5, "horizon":5}
          and solver["n_steps"] == 3 and solver["num_samples"] == 128 and solver["topk"] == 16
          and solver["var_scale"] == .25, "Search, seed or budget mismatch")
    active = 0
    check(len(t["solver_calls"]) == len(t["module_inputs"]) == (t["primitive_steps"]+24)//25
          and 0 < t["primitive_steps"] <= 50, "Extra solves")
    for i,(call,work) in enumerate(zip(t["solver_calls"], t["module_inputs"])):
        ids = [j for j,u in enumerate(t["live_steps"]) if u > 25*i]
        check(call["slots"] == ids and call["step"] == 25*i, "Changed live batch")
        n = len(ids)
        active += n
        check({k:len(v) for k,v in work.items()} == dict(encoder=2+8*n, intent_actor=5,
              action_encoder=11+24*n, predictor=5+20*n), "Additional model calls")
        check([s[0] for s in work["predictor"]] == [n]*5 + ([128]*15 + [1]*5)*n,
              "Extra candidates or different CEM slicing")
    timing = row["timing"]
    check(timing["get_cost_calls_sum"] == 4*active and timing["candidate_action_sequences_sum"] == 384*active
          and timing["candidate_action_steps_sum"] == 1920*active
          and timing["final_mean_rescored_sequences_sum"] == active, "Inconsistent budget receipt")
    check(len(row["episode_successes"]) == row["n_eval"] == len(t["live_steps"]) and
          all((done or l == 50) and 1 <= l <= 50 for done,l in zip(row["episode_successes"], t["live_steps"]))
          and row["successes"] == sum(row["episode_successes"]), "Inconsistent stops")
    check(executed(row).dtype == np.float32 and max(t["live_steps"]) == t["primitive_steps"],
          "Invalid command dtype or last step")
    if row["mode"] == "plain":
        check("selection" not in row and "array_digests" not in row, "Instrumented live reference")
    else:
        check(len(row["selection"]) == len(t["solver_calls"]), "Missing selection")
        for entry, call in zip(row["selection"], t["solver_calls"]):
            check(entry["slots"] == call["slots"] == [d["slot"] for d in entry["decisions"]] and
                  entry["selected"] == call["plan_sha256"] and
                  [d["selected"] for d in entry["decisions"]] == call["per_slot_sha256"],
                  "Changed slot order or selected actions")


def independent(first: np.ndarray, goal: np.ndarray, future: np.ndarray,
                original: np.ndarray, mode: str) -> np.ndarray:
    """Second implementation. Explicit Givens rotations and vector costs in float64."""
    if mode == "baseline":
        return original
    a, g, b = (np.asarray(v, dtype=np.float64) for v in (first, goal, future))
    obs = b[0,0]
    terminal = mode not in ("minimum", "mixed") and not mode.endswith("_mixed")
    y = b[:, -1:] if terminal else b[:, 1:]
    residual = y-g
    err = (residual**2).sum(2)
    native_rounding = original - err[:, -1]
    if mode not in ("minimum", "mixed"):
        kind = mode.removesuffix("_mixed")
        if mode == "constant":
            k = np.ones(err.shape)
        else:
            h = axis(np.insert(a, 1, g, axis=0), "replan_"+kind)
            if kind in ("observed", "last"):
                h = (obs-a[0]) if kind == "observed" else (a[-1]-a[-2])
                h = h/np.linalg.norm(h) if np.linalg.norm(h)>1e-6 else np.zeros_like(h)
            x = a[-1]-a[0]
            slope = float(x@h) / max(float(x@h)**2 + .05*np.dot(x,x), 1e-12)
            k = np.clip(((y-obs)*h).sum(2)*slope, -1., 1.)
        direction = -.5 if mode=="reverse" else .5
        err = np.square(residual + (direction*k)[:,:,None]*(obs-a[-1])).sum(2)
    err[:, -1] += native_rounding
    if terminal:
        return err[:, -1]
    return err.min(1) if mode == "minimum" else (err.min(1)+err[:, -1])/2


def pool_check(arrays: dict, slot: int, log: dict) -> tuple:
    actions, predictions, costs, goal = (arrays[f"{slot}_{k}"] for k in ("actions","paths","costs","goal"))
    check(actions.shape == (385,5,10) and predictions.shape == (385,6,192) and costs.shape == (385,)
          and goal.shape == (192,) and all(np.isfinite(x).all() for x in (actions,predictions,costs,goal)),
          "Wrong candidate grid")
    check(np.all(predictions[:,0] == predictions[0,0]) and actions.dtype == np.float32,
          "Changing start embedding or action type")
    check(all(log[k] == digest(v) for k,v in zip(("actions","paths","costs","goal"),
                                                (actions,predictions,costs,goal))), "Proposal digest mismatch")
    error = np.square(predictions[:,-1].astype(np.float64)-goal).sum(1)
    check(np.allclose(error, costs, atol=1e-5, rtol=1e-5), "Different nominal criterion")
    original = int(np.argmin(costs))
    check(log["slot"] == slot and log["winner"] == log["choice"] == original and
          log["selected"] == digest(actions[original]) and
          log["chosen_nominal_cost"] == log["nominal_cost"] == float(costs[original]), "Incorrect original winner")
    for j in (128, 256):
        check(np.array_equal(actions[j],actions[0]) and
              np.array_equal(actions[j+1],actions[np.argmin(costs[:j])]), "Missing elite preservation")
    return actions, predictions, costs, goal


def same_prefix(ref: dict, row: dict) -> None:
    reset.validate(row, ref["paired_reset"])
    for k in ("starts","task","train_seed","eval_seed","checkpoint","source","sdpa","action_history",
              "evaluation_config","physical_gpu_uuid","torch","contract"):
        check(row[k] == ref[k], "Changed "+k)
    a,b = ref["trace"],row["trace"]
    check(a["module_inputs"] == b["module_inputs"] and a["solver_calls"][0] == b["solver_calls"][0]
          and a["first_plan_executed_sha256"] == b["first_plan_executed_sha256"]
          and [u["inputs"] for u in a["solver_calls"]] == [u["inputs"] for u in b["solver_calls"]],
          "Unmatched Guarded A observation history")


def evaluate(base: dict, plain: dict, home: Path) -> dict:
    """Score all live candidates first. Only then load environment state and outcomes."""
    same_prefix(base, plain)
    sent = executed(base)
    check(np.array_equal(sent, executed(plain), equal_nan=True)
          and base["trace"]["live_steps"] == plain["trace"]["live_steps"]
          and base["trace"]["solver_calls"] == plain["trace"]["solver_calls"]
          and base["episode_successes"] == plain["episode_successes"], "Collector changed control")
    with np.load(home/base["cache"], allow_pickle=False) as handle:
        arrays = {k:handle[k] for k in handle}
    check({k:digest(v) for k,v in arrays.items()} == base["array_digests"], "Changed cache")
    t = base["trace"]
    first = arrays["initial_actions"]
    check(first.dtype == np.float32 and digest(first) == t["solver_calls"][0]["plan_sha256"]
          and arrays["first_path"].shape == (len(first),6,192) and arrays["goals"].shape == (len(first),192)
          and np.isfinite(arrays["first_path"]).all(), "Wrong first selected plan")
    stats = np.asarray(t["primitive_mean_scale"])
    check(digest(stats) == t["action_statistics_sha256"], "Changed units")
    raw = inverse_transform(first, stats)
    for i, length in enumerate(t["live_steps"]):
        h = min(length,25)
        check(np.array_equal(raw[i,:h],sent[:h,i]), "First actions changed")
        m = base["selection"][0]["decisions"][i]
        check(m["winner"] == m["choice"] and m["selected"] == digest(first[i])
              and m["goal"] == digest(arrays["goals"][i]), "First winner or goal changed")
    slots = [i for i,n in enumerate(t["live_steps"]) if n>25]
    check(slots == list(arrays.get("live", [])), "Survivor set changed")
    choices, proposals, errors, unique = {}, {}, [], {}
    for j,i in enumerate(slots):
        log = base["selection"][1]["decisions"][j]
        actions, paths, cost, goal = pool_check(arrays, i, log)
        check(np.allclose(goal, arrays["goals"][i], atol=1e-4, rtol=1e-4), "Different goal at replan")
        unique[str(i)] = len(set(a.tobytes() for a in actions))
        proposals[i] = inverse_transform(actions, stats)
        length = t["live_steps"][i]-25
        check(np.array_equal(proposals[i][log["winner"],:length],sent[25:25+length,i]),
              "Second plan not executed")
        args = (arrays["first_path"][i], goal, paths, cost)
        choices[i] = {}
        for mode in MODES:
            values = scores(*args, mode)
            check(np.array_equal(scores(*args, mode, gain=0.), cost), "Non-neutral zero gain")
            exact = independent(*args, mode)
            errors.append(float(np.abs(values-exact).max()))
            check(np.allclose(values, exact, rtol=1e-10, atol=1e-8) and np.argmin(values) == np.argmin(exact),
                  "Different independent re-ranking: "+mode)
            choices[i][mode] = int(values.argmin())
    conditions = initial_states(base,home)
    public = {}
    for i, init in enumerate(conditions):
        padded = np.full((50,2), np.nan, dtype=sent.dtype)
        padded[:len(sent)] = sent[:,i]
        result = simulate(init, base["eval_seed"]+i, padded[:25], padded[25:])
        check(result == (bool(base["episode_successes"][i]), t["live_steps"][i]),
              "Unmodified physical episode changed")
        public[i] = result
    runs, table = {}, {}
    for mode in MODES:
        facts = {}
        for i in slots:
            selected = choices[i][mode]
            command = proposals[i][selected]
            ref = choices[i]["baseline"]
            stamp = (i,digest(command))
            if stamp not in runs:
                runs[stamp] = (public[i] if selected==ref else
                    simulate(conditions[i], base["eval_seed"]+i, sent[:25,i], command))
            success, steps = runs[stamp]
            common = min(steps, t["live_steps"][i])-25
            changed = not np.array_equal(command[:common], sent[25:25+common,i])
            check(changed or (success,steps) == public[i], "No executed difference with changed outcome")
            facts[str(i)] = dict(original_winner=ref, choice=selected, changed_sent=changed,
                                 original=public[i][0], success=success, steps=steps,
                                 commands=digest(command))
        rescues = [int(i) for i,r in facts.items() if r["success"] and not r["original"]]
        harms = [int(i) for i,r in facts.items() if not r["success"] and r["original"]]
        table[mode] = dict(rows=facts, retained=len(slots), rescued=rescues, harmed=harms,
                           changed_sent=sum(v["changed_sent"] for v in facts.values()),
                           changed_choice=sum(v["choice"]!=v["original_winner"] for v in facts.values()),
                           successes=sum(base["episode_successes"])+len(rescues)-len(harms))
    return {"original":base["successes"], "samples":base["n_eval"], "replanned":len(slots),
            "max_rescore_error":max(errors, default=0.), "arms":table, "unique_proposals":unique,
            "evaluated_descriptors":len(slots)*385, "diagnostic_array_bytes":sum(a.nbytes for a in arrays.values())}


def report(folder: Path, home: Path) -> dict:
    check(folder.name in PANELS, "Unknown development panel")
    n, weights, seeds = PANELS[folder.name]
    paths = [folder/(runner.key("pusht", w, s, "baseline")+".json") for w,s in product(weights,seeds)]
    for mode in ("baseline", "plain"):
        required = {runner.key("pusht", w, s, mode)+".json" for w,s in product(weights,seeds)}
        check(required == {p.name for p in folder.glob(f"dev-*-{mode}.json")}, "Incomplete "+mode+" panel")
    facts = source_facts(home, "pusht", "dev", n, seeds)
    results, files = {}, {}
    for p in paths:
        name = p.stem.removesuffix("-baseline")
        old = folder/(name+"-plain.json")
        base, plain = read(p), read(old)
        for row, path, mode in zip((base,plain),(p,old),("baseline","plain")):
            check(row["mode"] == mode and path.stem == runner.key("pusht",row["train_seed"],row["eval_seed"],mode)
                  and row["n_eval"] == n, "Relabelled trial")
            validate(row, facts[row["eval_seed"]], home)
            files[path.name] = e1.sha256_file(path)
        item = evaluate(base,plain,home)
        results[name] = item
        print(name, item["original"], item["replanned"], item["max_rescore_error"],
              {m:[q["changed_sent"],q["successes"]] for m,q in item["arms"].items()},flush=True)
    return {"scope":"guarded_matched_replan_development", "cells":results, "inputs":files,
            "sources":{p.name:e1.sha256_file(p) for p in (Path(__file__),
                ROOT/"analysis/mqr_jepa_intact_replan.py",ROOT/"analysis/mqr_jepa_intact_recovery.py")}}


def check_deployed(folder: Path, home: Path, report: dict, modes: list[str]) -> dict:
    observed = {}
    for name,item in report["cells"].items():
        base = read(folder/f"{name}-baseline.json")
        facts = source_facts(home,"pusht","dev",base["n_eval"],[base["eval_seed"]])
        stats = np.asarray(base["trace"]["primitive_mean_scale"])
        with np.load(home/base["cache"], allow_pickle=False) as handle:
            pools = {int(i):(handle[f"{i}_actions"], handle[f"{i}_costs"]) for i in handle.get("live", [])}
        for m in modes:
            check(m in MODES and m!="baseline", "Not an intervention")
            p = folder/f"{name}-{m}.json"
            row = read(p)
            same_prefix(base,row)
            validate(row,facts[base["eval_seed"]],home)
            check(row["mode"] == m and row["array_digests"] == base["array_digests"] and
                  row["selection"][0] == base["selection"][0], "Different candidate pools or first choice")
            sent = executed(row)
            ctrl = item["arms"][m]
            for i,n in enumerate(base["trace"]["live_steps"]):
                if n <= 25:
                    check(row["trace"]["live_steps"][i] == n and
                          row["episode_successes"][i] == base["episode_successes"][i], "Early stop changed")
            if item["replanned"]:
                decisions = row["selection"][1]["decisions"]
                check(row["selection"][1]["original"] == base["selection"][1]["selected"] and
                      [d["slot"] for d in decisions] == list(pools), "Different original plan or active slots")
                picked = []
                for v,b in zip(decisions,base["selection"][1]["decisions"]):
                    i = v["slot"]
                    logged = ctrl["rows"][str(i)]
                    k = logged["choice"]
                    acts, costs = pools[i]
                    expected = inverse_transform(acts[k],stats)
                    picked.append(acts[k])
                    check(v == dict(b, choice=k, chosen_nominal_cost=float(costs[k]), selected=digest(acts[k]))
                          and logged["commands"] == digest(expected)
                          and expected[:logged["steps"]-25].tobytes() == sent[25:logged["steps"],i].tobytes()
                          and logged["steps"] == row["trace"]["live_steps"][i]
                          and logged["success"] == bool(row["episode_successes"][i]), "Live intervention changed")
                check(digest(np.stack(picked)) == row["selection"][1]["selected"], "Wrong selected plan")
            check(ctrl["successes"] == row["successes"], "Different deployed total")
            observed[p.name] = e1.sha256_file(p)
    return observed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--home", type=Path, default=e1.DEFAULT_HOME)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--compare-live", nargs="+")
    args = parser.parse_args()
    output = args.folder/"guarded_replay.json"
    result = report(args.folder,args.home)
    if output.exists() or args.verify:
        check(read(output) == result, "Guarded A replay changed")
    else:
        e1.write_json(output, result)
    if args.compare_live:
        print("Matched live runs",len(check_deployed(args.folder,args.home,result,args.compare_live)))


if __name__ == "__main__":
    main()
