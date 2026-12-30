"""Rebuild G1's HDF5 inputs, search trajectory, issued commands and control scores."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import EVAL, TRAIN, check, digest, executed, read, source_facts
from analysis.mqr_jepa_intact_outcomes import conditional_clusters
from analysis.mqr_jepa_intact_proposal import replay_slot
from analysis.mqr_jepa_intact_recovery import initial_states
from experiments import mqr_jepa_g1 as g1
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_panel as panel
from experiments import mqr_jepa_intact_reset as reset


def check_attempts(folder: Path, home: Path, row: dict, created: int = 0) -> list[dict]:
    """Bind attempts to artifacts. Preserve earlier failures and reject selective replacement."""
    coords = [row["train_seed"], row["eval_seed"], row["mode"]]
    name = g1.tag(*coords)
    logs = home/"cache/upstream"/folder.name
    arrays = home/"cache/g1"/folder.name
    tickets = sorted((folder/"requests").glob(name+"-*.json"))
    check(tickets and tickets[-1].stem == row["attempt_id"], "Missing accepted request")
    attempts = {q.stem for q in tickets}
    actual = {q.name.split(".")[0] for base in (logs, arrays) for q in base.glob(name+"-*")}
    check(actual <= attempts, "Unregistered evaluation attempt")
    summary = []
    for ticket in tickets:
        t = read(ticket)
        trial = t["attempt_id"]
        check(ticket.stem == trial == f"{name}-{t['issued_ns']}" and t["key"] == coords
              and t["selection"] == row["selection_sha256"]
              and created < t["issued_ns"] < row["rollout_started_ns"] < row["rollout_finished_ns"],
              "Wrong ticket, timestamp or split")
        out = logs/(trial+".txt.json")
        cache = arrays/(trial+".npz")
        stream = logs/(trial+".stdout")
        accepted = trial == row["attempt_id"]
        if accepted:
            check(home/row["upstream"] == out and out.is_file() and stream.is_file()
                  and e1.sha256_file(stream) == row["stdout_sha256"]
                  and (home/row["cache"] == cache if row["mode"] != "plain" else not cache.exists()),
                  "Files from a different attempt")
        elif out.exists():
            previous = read(out)
            check(previous["metrics"]["episode_successes"] == row["episode_successes"]
                  and list(map(list, zip(previous["eval_episodes"], previous["eval_start_steps"], strict=True)))
                  == row["starts"], "An earlier completed attempt disagrees")
        summary.append(dict(attempt=trial, accepted=accepted, request=e1.sha256_file(ticket),
                            sidecar=e1.sha256_file(out) if out.exists() else None,
                            arrays_present=cache.exists(), log_present=stream.exists()))
    return summary


def validate(row: dict, facts: dict, home: Path) -> None:
    """Verify identical official planning costs per live slot, independent of success."""
    reset.validate(row)
    t = row["trace"]
    smoke = row["selection_sha256"] == "smoke"
    key = (row["train_seed"], row["eval_seed"], row["mode"])
    check(key in g1.cells(smoke) and row["task"] == "pusht" and row["actuator"] == "nominal"
          and (row["split"], row["n_eval"]) == (("dev", 12) if smoke else ("official", 100)),
          "Unexpected panel coordinates")
    check(row["source"] == g1.guarded.source_hashes() and row["torch"] == str(torch.__version__)
          and row["physical_gpu_uuid"] == panel.environment()["gpu"], "Wrong source or device")
    for name, value in facts.items():
        check(row.get(name, t.get(name)) == value, "Input drift in " + name)
    for name, value in row["runtime_source"].items():
        check(value == row["source"]["guarded" if name == "abcd_solvers.py" else name], "Runtime drift")
    manifest = read(home/"meta/e1_MANIFEST.json")
    pack, = [p for p in manifest["training_seeds"] if p["seed"] == key[0]]
    model, = [s for s in pack["shards"] if s["task"] == "pusht"]
    check(model["sha256"] == row["checkpoint"]["sha256"], "Wrong weight")
    cfg, contract = row["evaluation_config"], row["contract"]
    solver, hist = cfg["solver"], row["action_history"]
    check(hist["mode"] == "expert_continuation" and not hist["target_action_visible"]
          and not hist["current_dataset_row_action_used"] and row["sdpa"]["effective_policy"] == "math_only"
          and bool(cfg["eval"].get("episode_manifest")) == smoke, "Changed history, statistics or attention")
    check(contract["protocol"] == "official" and contract["inference_mode"] == "guarded_a"
          and contract["global_best_preserved"] == contract["direct_reference_preserved"] == "true"
          and solver["_target_"] == "abcd_solvers.GuardedCEMSolver"
          and (solver["num_samples"], solver["topk"], solver["n_steps"], solver["batch_size"],
               solver["var_scale"]) == (128, 16, 3, 1, .25)
          and solver["seed"] == cfg["seed"] == key[1] and cfg["eval"]["eval_budget"] == 50
          and cfg["eval"]["goal_offset_steps"] == 25 and cfg["eval"]["num_eval"] == row["n_eval"]
          and cfg["plan_config"] == dict(action_block=5, receding_horizon=5, horizon=5), "Different G1 solver")
    side = home/row["upstream"]
    check(e1.sha256_file(side) == row["upstream_sha256"], "Upstream output changed")
    ref = read(side)
    scores = ref["metrics"]
    check(list(map(list, zip(ref["eval_episodes"], ref["eval_start_steps"], strict=True))) == row["starts"]
          and scores["episode_successes"] == row["episode_successes"]
          and scores["solver_timing"] == row["timing"] and ref["evaluation_contract"] == contract
          and ref["checkpoint_audit"] == row["checkpoint"] and ref["action_history_protocol"] == hist
          and ref["runtime_source_sha256"] == row["runtime_source"] and ref["sdpa"] == row["sdpa"]
          and np.isclose(scores["success_rate"], row["successes"]*100/row["n_eval"]), "Upstream mismatch")
    steps = t["live_steps"]
    check(len(steps) == row["n_eval"] == len(row["episode_successes"]) and min(steps) >= 1
          and max(steps) == t["primitive_steps"] <= 50 and sum(row["episode_successes"]) == row["successes"]
          and all(s in (0, 1) and (s or k == 50) for s, k in zip(row["episode_successes"], steps))
          and len(t["solver_calls"]) == len(t["module_inputs"]) == (max(steps)+24)//25, "Wrong terminal")
    check(executed(row).dtype == np.float32
          and digest(np.array(t["primitive_mean_scale"])) == facts["action_statistics_sha256"],
          "Invalid action scale")
    active = 0
    for j, (call, work) in enumerate(zip(t["solver_calls"], t["module_inputs"])):
        slots = [i for i, k in enumerate(steps) if k > 25*j]
        n = len(slots)
        active += n
        check(call["slots"] == slots and call["step"] == 25*j and
              {k: len(x) for k, x in work.items()} == dict(encoder=2+8*n, intent_actor=5,
                                                           predictor=5+20*n, action_encoder=11+24*n)
              and [s[0] for s in work["predictor"]] == [n]*5+([128]*15+[1]*5)*n,
              "Additional neural calls or different planning batch")
    timing = row["timing"]
    check(timing["get_cost_calls_sum"] == 4*active and timing["candidate_action_sequences_sum"] == 384*active
          and timing["candidate_action_steps_sum"] == 1920*active
          and timing["final_mean_rescored_sequences_sum"] == active, "Different number of searches")
    if row["mode"] == "plain":
        check(not {"selection", "extension", "cache", "array_digests"}.intersection(row), "Modified anchor")
        return
    check(row["extension"]["sources"] == g1.proposal.sources() and len(row["selection"])
          == len(t["solver_calls"]) == len(row["extension"]["diagnostics"]), "Missing decisions")
    for item, call in zip(row["selection"], t["solver_calls"]):
        check(item["slots"] == call["slots"] == [s["slot"] for s in item["decisions"]]
              and item["selected"] == call["plan_sha256"] and call["per_slot_sha256"]
              == [s["selected"] for s in item["decisions"]], "Selection drift")


def physics(row: dict, home: Path) -> int:
    """Reproduce first success in the unmodified task, without giving any state to G1."""
    from stable_worldmodel.envs.pusht.env import PushT

    sent = executed(row)
    steps = row["trace"]["live_steps"]
    prefix = np.empty((min(25, len(sent))+2, len(steps), 10), dtype="<f8")

    def state(env):
        a, b = env.agent, env.block
        return (*a.position, *a.velocity, *b.position, b.angle, *b.velocity, b.angular_velocity)

    for i, (x, y) in enumerate(initial_states(row, home)):
        env = PushT()
        try:
            env.reset(seed=row["eval_seed"]+i)
            prefix[0, i] = state(env)
            env._set_state(x)
            env._set_goal_state(y)
            prefix[1, i] = state(env)
            for t in range(steps[i]):
                _, _, term, trunc, _ = env.step(sent[t, i])
                check(not trunc and term == (bool(row["episode_successes"][i]) and t+1 == steps[i]),
                      "Wrong physical stop")
                if t < 25:
                    prefix[t+2, i] = state(env)
            if steps[i] < 25:
                prefix[steps[i]+2:, i] = state(env)
        finally:
            env.close()
    receipt = row["paired_reset"]
    check([sha256(x.tobytes()).hexdigest() for x in prefix] ==
          [receipt["reset_sha256"], receipt["restored_sha256"], *receipt["physical_prefix"]],
          "Physics or reset drift")
    return sum(steps)


def replay(row: dict, home: Path) -> dict:
    """Rebuild CUDA noise and elites, fit independent augmented least squares, replay commands."""
    total = physics(row, home)
    if row["mode"] == "plain":
        return dict(verified_steps=total)
    path = home / row["cache"]
    check(e1.sha256_file(path) == row["cache_sha256"], "Raw pool changed")
    gen = torch.Generator(device="cuda").manual_seed(row["eval_seed"])
    stats = np.array(row["trace"]["primitive_mean_scale"])
    sent = executed(row)
    hashes, reports = {}, []
    with np.load(path, allow_pickle=False) as handle:
        for j, item in enumerate(row["selection"]):
            summaries = row["extension"]["diagnostics"][j]
            mode = g1.schedule(row["mode"], j)
            for i, decision, log in zip(item["slots"], item["decisions"], summaries, strict=True):
                control, info, stamps = replay_slot(handle, f"{j}_{i}", decision, log, mode, gen, stats)
                n = min(25, row["trace"]["live_steps"][i]-25*j)
                check(n > 0 and control[:n].tobytes() == sent[25*j:25*j+n, i].tobytes(), "Wrong command")
                hashes.update(stamps)
                reports.append(info)
        check(row["array_digests"] == hashes and set(hashes) == set(handle), "Mismatched raw pools")
    return dict(verified_steps=total, slots=len(reports), queries=385*len(reports),
                max_error=max(r["max_inverse_error"] for r in reports),
                max_stats_bytes=max(r["max_bytes"] for r in reports),
                changed_candidates=sum(r["changed"] for r in reports),
                winners=dict(Counter(r["winner_type"] for r in reports)))


def changes(ref: dict, other: dict) -> list[dict]:
    """Accumulate only actual shared-prefix differences and track random-stream offsets."""
    a, b = executed(ref), executed(other)
    ia, ib = 0, 0
    records = []
    for i, start in enumerate(ref["starts"]):
        la, lb = ref["trace"]["live_steps"][i], other["trace"]["live_steps"][i]
        n = min(la, lb)
        diff = (a[:n, i] != b[:n, i]).any(1)
        sa, sb = ref["episode_successes"][i], other["episode_successes"][i]
        check(diff.any() or (la, sa) == (lb, sb), "Different result on identical commands")
        records.append(dict(source=start[0], start=start[1], weight=ref["train_seed"],
                            draw=ref["eval_seed"], slot=i, base=sa, result=sb,
                            early_ref=la <= 25, early=lb <= 25, first_changed=bool(diff[:25].any()),
                            second_changed=bool(diff[25:].any()), common=n > 25,
                            shifted=n > 25 and ia != ib))
        ia += int(la > 25)
        ib += int(lb > 25)
    return records


def summarize(rows: list[dict]) -> dict:
    check(bool(rows), "Empty paired analysis")
    y = np.array([r["result"]-r["base"] for r in rows], dtype=np.int64)
    ids = np.array([r["weight"] for r in rows])
    seeds = np.unique(ids)
    effect = [int(y[ids == s].sum()) for s in seeds]
    check(len({int((ids == s).sum()) for s in seeds}) == 1, "Different weight denominators")
    samples = np.array(list(product([-1, 1], repeat=len(seeds)))) @ np.asarray(effect)
    spec = g1.specification()
    cluster, _ = conditional_clusters(np.array([[r["source"], r["start"]] for r in rows]), y[:, None],
                                      np.random.default_rng(spec["conditional_seed"]), spec["conditional_draws"])
    counters = {k: sum(r[k] for r in rows) for k in ("base", "result", "early_ref", "early", "first_changed",
                                                     "second_changed", "common", "shifted")}
    return dict(n=len(rows), **counters, rescued=int((y > 0).sum()), harmed=int((y < 0).sum()),
                delta=float(y.mean()), net_by_weight={str(w): v for w, v in zip(seeds, effect)},
                two_sided=float((abs(samples) >= abs(y.sum())).mean()), source=cluster,
                shifted_net=sum(r["result"]-r["base"] for r in rows if r["shifted"]),
                changed_sent=sum(r["first_changed"] or r["second_changed"] for r in rows),
                queries_base=385*(2*len(rows)-counters["early_ref"]),
                queries=385*(2*len(rows)-counters["early"]))


def report(folder: Path, selection: str, home: Path) -> dict:
    smoke = selection == "smoke"
    keys = g1.cells(smoke)
    check({g1.tag(*key) for key in keys} == {p.stem for p in folder.glob("pusht-*.json")},
          "All G1 arms must be present before scoring")
    lock = None if smoke else g1.frozen(selection)
    if not smoke:
        panel.verify_assets(home, ["pusht"])
    facts = source_facts(home, "pusht", "dev" if smoke else "official", 12 if smoke else 100,
                         [32171] if smoke else EVAL)
    e1.bind_gpu()
    pairs = [(a, "plain") for a in g1.ARMS[1:]] + [("both_ring", a) for a in g1.ARMS[3:]]
    records = {f"{a}_vs_{b}": [] for a, b in pairs}
    checks = {}
    for weight, draw in sorted({k[:2] for k in keys}):
        raw = {}
        for arm in g1.ARMS:
            name = g1.tag(weight, draw, arm)
            path = folder/(name+".json")
            row = raw[arm] = read(path)
            check(row["selection_sha256"] == selection and (row["train_seed"], row["eval_seed"], row["mode"])
                  == (weight, draw, arm), "Missing or swapped cell")
            tickets = check_attempts(folder, home, row, 0 if smoke else lock["created_ns"])
            validate(row, facts[draw], home)
            if arm != "plain":
                g1.pair_check(raw["plain"], row, raw["late_neutral"], raw.get("both_ring"))
            checks[name] = dict(raw=e1.sha256_file(path), attempts=tickets, **replay(row, home))
            print("G1 verified", name, flush=True)
        for a, b in pairs:
            records[f"{a}_vs_{b}"].extend(changes(raw[b], raw[a]))
    return dict(scope="smoke" if smoke else "official_pusht_guarded_only", selection=selection, checks=checks,
                summary={k: summarize(v) for k, v in records.items()}, records=records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--smoke", type=Path)
    where.add_argument("--selection")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    folder = args.smoke.resolve() if args.smoke else g1.OUTPUT
    check((args.smoke is None) == (folder == g1.OUTPUT), "Wrong audit split")
    result = report(folder, "smoke" if args.smoke else args.selection, e1.DEFAULT_HOME)
    path = folder/"summary.json"
    if args.verify or path.exists():
        check(result == read(path), "G1 replay changed")
    else:
        panel.create(path, result)
    for name, d in result["summary"].items():
        print(name, d["base"], d["result"], d["rescued"], d["harmed"], d["net_by_weight"])


if __name__ == "__main__":
    main()
