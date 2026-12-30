"""Independent paired search and physical replay for the G2 development comparison."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intact_proposal as replay
from analysis.mqr_jepa_intact_audit import check, digest, executed, read
from analysis.mqr_jepa_intact_guarded import inverse_transform, pool_check
from analysis.mqr_jepa_intact_outcomes import Outcomes, analyze
from analysis import mqr_jepa_intact_outcomes as statistics
from analysis.mqr_jepa_intact_recovery import initial_states, simulate
from experiments import mqr_jepa_g2 as run
from experiments.mqr_jepa_intact_eval import bind_gpu, sha256_file, write_json


def vector(path: np.ndarray, width: float, mode: str) -> np.ndarray:
    """Use trigonometric rotations from the earlier independent search verifier."""
    steps = path[:, 1:].astype(float)-path[:, :1]
    if mode == "endpoint":
        return steps[:, -1]
    if width < 1.e-8:
        return np.zeros_like(steps[:, -1])
    h = replay.rotations(steps, width, mode)
    norm = np.linalg.norm(h, axis=1)
    return h*(np.linalg.norm(steps[:, -1], axis=1)/np.where(norm > 1.e-12, norm, np.inf))[:, None]


def adjusted(method: str, first: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Refit each single-sample transfer from the original winning path and current image."""
    mode = {"feedback_swap": "swap", "feedback_sum": "sum", "feedback_endpoint": "endpoint"}.get(method, "ring")
    previous = first.astype(float)
    width = float(np.linalg.norm(np.diff(previous, axis=0))/np.sqrt(5.))
    key = vector(previous[None], width, "swap" if method == "key_swap" else mode)[0]
    query = vector(current, width, mode)
    coeff = []
    for x in query:
        denom = x@x+key@key
        coeff.append(x@key/denom if denom > 1.e-24 else 0.)
    beta = np.array(coeff)
    if method == "constant_feedback":
        beta[:] = .5
    if method == "reference_feedback":
        beta[:] = beta[0]
    r = current[0, 0].astype(float)-previous[-1]
    if method == "wrong_feedback":
        r = r[(np.arange(len(r))-len(r)//2) % len(r)]
    expected = current.astype(float)
    expected[:, -1] += np.outer(beta, r)
    return expected, beta


def mismatch(a: np.ndarray, z: np.ndarray, g: np.ndarray) -> tuple:
    """Compute the intentionally wrong association independently within each round."""
    dx = (a.astype(float)-a[0]).reshape(len(a), 5, 5, -1).mean(2).reshape(len(a), -1)
    dp = z[:, 1:].astype(float)-z[0, 1:]
    width = np.linalg.norm(np.diff(dp[:128], axis=1, prepend=np.zeros_like(dp[:128, :1])))/np.sqrt(640.)
    desired = g.astype(float)-z[0, -1]
    if min(width, np.linalg.norm(desired), np.linalg.norm(dx[-128:])/np.sqrt(128.),
           np.linalg.norm(dp[-128:, -1])/np.sqrt(128.)) < 1.e-8:
        return width, 0., None
    motion = np.linspace(desired/5., desired, 5)
    h = replay.rotations(np.vstack([dp, motion[None]]), width, "ring")
    scale = np.linalg.norm(dp[:128, -1])/max(np.linalg.norm(h[:128]), 1.e-8*np.sqrt(128.))
    idx = np.arange(len(dx)).reshape(-1, 128)
    permuted = idx[:, [0, *range(65, 128), *range(1, 65)]].reshape(-1)
    out = np.column_stack((dp[:, -1], h[permuted]*scale))
    target = np.r_[desired, h[-1]*scale]
    jac = replay.ridge(dx-dx.mean(0), out-out.mean(0))
    delta = replay.ridge(jac.T, target-out.mean(0)+dx.mean(0)@jac)
    return width, scale, (delta*min(1., .75*np.sqrt(10.)/max(np.linalg.norm(delta), 1.e-12))).reshape(5, 2)


def estimate(actions: np.ndarray, latent: np.ndarray, goal: np.ndarray, first: np.ndarray,
             method: str, receipt: dict) -> tuple:
    """Verify compressed feedback and solve via augmented least squares, not the deployed Gram solve."""
    check(receipt["method"] == method and receipt["updates"]*128 == len(actions), "Wrong proposal method")
    mode, z = method, latent
    if method in run.learner.FEEDBACK:
        z, beta = adjusted(method, first, latent)
        check(receipt["memory_bytes"] == 8*(2*latent.shape[-1]+1)
              and np.allclose(beta[-128:], receipt["coefficients"], atol=1.e-12, rtol=1.e-10)
              and np.max(abs(beta)) <= .5+1.e-12, "Wrong online transfer")
        mode = "endpoint"
    else:
        check(receipt["memory_bytes"] == 0 and receipt["coefficients"] is None, "Unexpected feedback")
    if method == "mismatch":
        width, ratio, result = mismatch(actions, z, goal)
    else:
        mode = {"plain": "neutral", "duplicate": "endpoint"}.get(mode, mode)
        width, ratio, result = replay.estimate(actions, z, goal, mode)
        if method == "duplicate" and result is not None:
            ratio = 1.
    check(np.allclose([width, ratio], [receipt["scale"], receipt["ratio"]], rtol=1.e-9, atol=1.e-11),
          "Different regression scales")
    if result is None:
        check(receipt["offset"] is None, "Updated without information")
        return None, 0.
    fitted = np.asarray(receipt["offset"])
    check(receipt["regression_rows"] == len(actions) and np.allclose(result, fitted, rtol=1.e-9, atol=1.e-10)
          and np.linalg.norm(fitted) <= .75*np.sqrt(fitted.size)+1.e-12, "Different inverse fit")
    return fitted, float(np.max(abs(result-fitted)))


def search(handle, row: dict, index: int, first: np.ndarray, generator) -> tuple:
    """Rebuild the complete search, including original noise before each replacement."""
    entry = row["selection"]["decisions"][index]
    slot = row["selection"]["slots"][index]
    log = row["diagnostics"][index]
    names = ("actions", "paths", "costs", "goal", "raw")
    arrays = {f"{slot}_{k}": handle[f"0_{slot}_{k}"] for k in names}
    hashes = {"0_"+k: digest(v) for k, v in arrays.items()}
    actions, latent, costs, goal = pool_check(arrays, slot, entry)
    raw = arrays[f"{slot}_raw"]
    check(log["slot"] == slot and len(log["rounds"]) == 3
          and log["first_round"] == {k: digest(v[:128]) for k, v in
                                      (("raw", raw), ("paths", latent), ("costs", costs))}
          and np.array_equal(raw[:128], actions[:128]), "Different initial search")
    original = torch.tensor(actions[0:1], device="cuda")
    best = mean = original.clone()
    std = torch.full_like(mean, .25)
    err = 0.
    for epoch in range(3):
        i = 128*epoch
        sample = torch.randn((1, 128, 5, 10), device="cuda", dtype=torch.float32, generator=generator)
        check(run.e1.array_digest(sample) == row["draws"][index*3+epoch], "Mismatched normal stream")
        nominal = sample*std[:, None]+mean[:, None]
        nominal[:, 0], nominal[:, 1] = original, best
        batch = nominal[0].cpu().numpy()
        check(np.array_equal(batch, raw[i:i+128]), "Changed Gaussian proposals or elites")
        report = log["rounds"][epoch]
        if epoch:
            offset, delta = estimate(actions[:i], latent[:i], goal, first,
                                     row["method"], log["rounds"][epoch-1])
            err = max(err, delta)
            if offset is not None:
                center = mean[0].cpu().numpy()
                for j in range(65, 128):
                    weight = (1+(j-65)//21)/2.
                    perturb = (batch[j].astype(float)-center).reshape(5, 5, 2).sum(1)/np.sqrt(5.)
                    if (j-65) % 21 == 0:
                        perturb.fill(0.)
                    batch[j] = (actions[0].reshape(5, 5, 2)+(weight*offset+perturb)[:, None]).reshape(5, 10)
        check(np.array_equal(batch[:65], actions[i:i+65])
              and np.allclose(batch, actions[i:i+128], rtol=2.e-7, atol=1.e-7), "Changed intervention")
        elite_idx = torch.topk(torch.tensor(costs[i:i+128], device="cuda"), 16, largest=False).indices
        elite = torch.tensor(actions[i:i+128], device="cuda")[elite_idx]
        mean = elite.mean(0, keepdim=True)
        std = elite.std(0, keepdim=True, unbiased=False).clamp(min=.0001, max=10.)
        check(report["elite"] == elite_idx.tolist() and report["mean"] == digest(mean[0].cpu().numpy()),
              "Elite drift")
        best = torch.tensor(actions[np.argmin(costs[:i+128])][None], device="cuda")
    check(np.array_equal(actions[-1], mean[0].cpu().numpy()) and np.array_equal(raw[-1], actions[-1])
          and log["changed"] == int((raw != actions).any((1, 2)).sum()), "Incorrect final mean")
    winner = entry["winner"]
    # Only round one has identical actions and JEPA paths across all arms.
    # Diagnose order and feedback on that common set, before planning diverges.
    common = None
    if row["method"] in run.learner.FEEDBACK:
        v = latent[:128]
        _, coeff = adjusted(row["method"], first, v)
        _, main = adjusted("feedback_ring", first, v)
        error = np.linalg.norm(v[0, 0].astype(float)-first[-1])
        common = dict(residual_norm=float(error), beta_min=float(coeff.min()), beta_max=float(coeff.max()),
                      beta_mean=float(coeff.mean()), beta_sd=float(coeff.std()),
                      beta_reference=float(coeff[0]), beta_mae_to_ring=float(abs(coeff-main).mean()),
                      relative_to_reference_rms=float(error*np.sqrt(np.mean((coeff-coeff[0])**2))))
    return actions[winner].copy(), dict(winner=winner, changed=log["changed"], max_error=err,
                                        stats_bytes=max(v["regression_bytes"] for v in log["rounds"][:2]),
                                        common=common, winning_cost=float(costs[winner])), hashes


def branch(folder: Path, key: str, label: str, base: dict, prior: np.ndarray,
           generator_state: torch.Tensor, reference: dict | None, created: int) -> tuple:
    path = folder/(label+".json")
    ticket = read(folder/"requests"/path.name)
    row = read(path)
    check(row["selection_id"] == ticket["selection"] == key and row["prefix"] == ticket["prefix"]
          and ticket["name"] == run.tag(row["weight"], row["draw"], row["stream"], row["method"]) == label
          and created < ticket["issued_ns"] < row["started_ns"] < row["finished_ns"],
          "Wrong branch registration")
    if reference is not None:
        run.common(reference, row)
    origin = base["trace"]["solver_calls"][1]
    slots = origin["slots"]
    n = len(slots)
    timing = row["timing"]
    check(row["inputs"] == origin["inputs"] and row["selection"]["slots"] == slots
          and row["module_inputs"] == base["trace"]["module_inputs"][1]
          and len(row["draws"]) == n*3 and timing["get_cost_calls_sum"] == n*4
          and timing["candidate_action_sequences_sum"] == 384*n
          and timing["candidate_action_steps_sum"] == 1920*n
          and timing["final_mean_rescored_sequences_sum"] == n
          and row["history_bytes"] == (n*3080 if row["method"] in run.learner.FEEDBACK else 0)
          and row["replay_first_path_bytes"] == prior[slots].nbytes,
          "Ill-matched call or storage budget")
    cache = run.HOME/row["cache"]
    check(sha256_file(cache) == row["cache_sha256"] and
          cache.name == f"{label}-{row['started_ns']}.npz", "Changed pool file")
    gen = torch.Generator(device="cuda")
    gen.set_state(generator_state)
    hashes, plans, checks = {}, [], []
    with np.load(cache, allow_pickle=False) as data:
        for i, slot in enumerate(slots):
            action, info, values = search(data, row, i, prior[slot], gen)
            hashes.update(values)
            plans.append(action)
            checks.append(info)
            if row["method"] == "plain" and row["stream"] == "original":
                for field in ("paths", "actions", "goal", "costs"):
                    k = f"{slot}_{field}"
                    check(hashes["0_"+k] == base["array_digests"][k], "Different original solver trajectory")
        check(hashes == row["array_digests"] and set(data) == set(hashes), "Missing pool arrays")
    plan = np.stack(plans)
    check(digest(plan) == row["selection"]["selected"], "Different selected commands")
    receipt = dict(file=sha256_file(path), checks=checks, history_bytes=row["history_bytes"],
                   replay_first_path_bytes=row["replay_first_path_bytes"],
                   online_peak_if_saved_at_t0=base["n_eval"]*row["history_bytes"]//n,
                   precompute_ns=row["precompute_ns"], proposal_ns=row["proposal_ns"])
    return row, receipt, inverse_transform(plan, np.array(base["trace"]["primitive_mean_scale"]))


def limits(commands: np.ndarray) -> dict:
    """Report the physical relative commands, without changing the environment's clipping behavior."""
    check(commands.ndim == 2 and commands.shape[1] == 2 and len(commands) > 0
          and np.isfinite(commands).all(), "Expected finite two-axis physical commands")
    magnitude = np.abs(commands)
    return dict(steps=len(commands), peak=magnitude.max(0).tolist(), outside=int((magnitude > 1.).any(1).sum()),
                coordinates=(magnitude > 1.).sum(0).tolist())


def outcomes(base: dict, commands: dict, slots: list, stream: str, first_plans: np.ndarray) -> list:
    """Execute the committed winner in each branch. Never pass physics to the proposal code."""
    initial = initial_states(base, run.HOME)
    issued = executed(base)
    where = {s: i for i, s in enumerate(slots)}
    records = []
    for i, pair in enumerate(base["starts"]):
        steps = base["trace"]["live_steps"][i]
        first = first_plans[i]
        pre = issued[:min(steps, 25), i]
        check(np.array_equal(pre, first[:len(pre)]), "Initial physical commands changed")
        row = dict(start=pair, weight=base["train_seed"], draw=base["eval_seed"], slot=i, live=i in where,
                   first_full=limits(first), first_issued=limits(pre), outcomes={})
        if i not in where:
            check(steps <= 25 and base["episode_successes"][i] == 1, "Unresolved common prefix")
            for mode in run.ARMS:
                row["outcomes"][mode] = dict(success=1, duration=steps, changed=False, issued=None)
        else:
            j = where[i]
            for mode in run.ARMS:
                plan = commands[mode][j]
                success, duration = simulate(initial[i], base["eval_seed"]+i, issued[:25, i], plan)
                check(25 < duration <= 50, "Wrong control boundary")
                if mode == "plain" and stream == "original":
                    check(np.array_equal(plan[:steps-25], issued[25:steps, i])
                          and (int(success), duration) == (base["episode_successes"][i], steps),
                          "Failed to reproduce the factual rollout")
                previous = row["outcomes"].get("plain")
                length = min(previous["duration"], duration)-25 if previous else duration-25
                changed = not np.array_equal(commands["plain"][j, :length], plan[:length])
                if previous and not changed:
                    check((previous["success"], previous["duration"]) == (int(success), duration),
                          "Different outcome without actual intervention")
                row["outcomes"][mode] = dict(success=int(success), duration=duration, changed=changed,
                                             issued=digest(plan[:duration-25]), full_limits=limits(plan),
                                             issued_limits=limits(plan[:duration-25]))
        records.append(row)
    return records


def bounds(rows: list, name: str, difference: np.ndarray) -> dict:
    """Count exposure to the nominal action limit, including any paired outcome changes."""
    def summarize(reports: list, other: list) -> dict:
        outside = np.array([bool(r and r["outside"]) for r in reports], dtype=bool)
        paired = outside | np.array([bool(r and r["outside"]) for r in other], dtype=bool)
        seen = [r for r in reports if r]
        return dict(trajectories=len(seen), outside_trajectories=int(outside.sum()),
                    steps=sum(r["steps"] for r in seen), outside_steps=sum(r["outside"] for r in seen),
                    peak=[max((r["peak"][i] for r in seen), default=None) for i in range(2)],
                    coordinates=[sum(r["coordinates"][i] for r in seen) for i in range(2)],
                    rescued_with_either_outside=int((paired & (difference > 0)).sum()),
                    harmed_with_either_outside=int((paired & (difference < 0)).sum()))
    results = {}
    for key in ("full", "issued"):
        initial = [r["first_"+key] for r in rows]
        results["first_"+key] = summarize(initial, initial)
        def phase(method):
            return [r["outcomes"][method][key+"_limits"] if r["live"] else None for r in rows]
        results["second_"+key] = summarize(phase(name), phase("plain"))
    return results


def compare(rows: list, design: dict) -> dict:
    """Pair by source across all three weights and report each noise experiment separately."""
    y = {m: np.array([r["outcomes"][m]["success"] for r in rows]) for m in run.ARMS}
    starts = np.array([r["start"] for r in rows])
    train = np.array([r["weight"] for r in rows])
    live = np.array([r["live"] for r in rows])
    ids = np.unique(starts[:, 0])
    check(len(ids)*len(np.unique(train)) == len(rows) and
          all(np.array_equal(np.sort(starts[train == w, 0]), ids) for w in np.unique(train)) and
          len(np.unique(starts, axis=0)) == len(ids), "Repeated or unpaired study sources")
    controls = [m for m in run.ARMS if m not in ("plain", design["primary"])]
    # The generic paired statistic uses 'direct' to denote its baseline.
    scores = {"direct" if k == "plain" else k: v for k, v in y.items()}
    data = Outcomes(np.full(len(y["plain"]), "pusht"), train, starts, live, scores)
    with patch.object(statistics, "SEED", design["bootstrap_seed"]):
        primary = analyze(data, design["primary"], controls, repeats=design["bootstrap"])
    primary["comparisons"]["plain"] = primary["comparisons"].pop("direct")
    primary["overlap_vs_plain"] = primary.pop("overlap_vs_direct")
    changes = {}
    for k, v in y.items():
        diff = v-y["plain"]
        changed_vs_primary = sum(r["outcomes"][k]["issued"] != r["outcomes"][design["primary"]]["issued"]
                                 for r in rows)
        check(changed_vs_primary >= int((v != y[design["primary"]]).sum()), "Change without intervention")
        changes[k] = dict(success=int(v.sum()), rescued=int((diff > 0).sum()), harmed=int((diff < 0).sum()),
                          changed=sum(r["outcomes"][k]["changed"] for r in rows),
                          issued_diff_vs_primary=changed_vs_primary,
                          bounds=bounds(rows, k, diff),
                          net={str(s): int(diff[train == s].sum()) for s in np.unique(train)})
    return dict(n=len(rows), sources=len(ids), replanned=int(live.sum()), early=int((~live).sum()),
                candidate_queries_per_method=385*(len(rows)+int(live.sum())), changes=changes, primary=primary)


def audit(folder: Path, root: Path, key: str, smoke: bool) -> dict:
    lock = run.panel.selection(folder, key)
    design = lock["design"]
    check(design == run.design(root, smoke), "Implementation changed after selection")
    verified = read(root/"verified_prefix.json")
    scheduled, cells = set(), {}
    for w, d in product(design["weights"], design["draws"]):
        path = run.run.cell(root, w, d, "baseline")
        stamp = verified["checked"][f"{w}_{d}"]["baseline"]
        check(sha256_file(path) == stamp, "Different first search")
        base = read(path)
        cells[w, d] = (base, stamp)
        if len(base["trace"]["solver_calls"]) == 2:
            scheduled.update(run.tag(w, d, stream, method)+".json" for stream, method in
                             product(run.STREAMS, run.ARMS))
    check(scheduled == {p.name for p in folder.glob("w*-d*-*.json")}
          == {p.name for p in (folder/"requests").glob("*.json")}, "Incomplete paired replay")
    bind_gpu()
    records, checks = {stream: [] for stream in run.STREAMS}, {}
    for (w, d), (base, stamp) in cells.items():
        check(sha256_file(run.HOME/base["cache"]) == base["cache_sha256"], "Different prefix cache")
        with np.load(run.HOME/base["cache"], allow_pickle=False) as logged:
            prior = logged["first_path"]
            slots = logged["live"].tolist() if "live" in logged else []
            for stream in run.STREAMS:
                ref, controls = None, {}
                if slots:
                    state = (torch.from_numpy(logged["generator"]) if stream == "original" else
                             torch.Generator(device="cuda").manual_seed(1000000+d).get_state())
                    for method in run.ARMS:
                        label = run.tag(w, d, stream, method)
                        item, checks[label], controls[method] = branch(
                            folder, key, label, base, prior, state, ref, lock["created_ns"])
                        check(item["prefix"] == stamp, "Different observed trajectory")
                        if method == "plain":
                            ref = item
                first = inverse_transform(logged["initial_actions"], np.array(base["trace"]["primitive_mean_scale"]))
                records[stream].extend(outcomes(base, controls, slots, stream, first))
                print("G2 verified", w, d, stream, flush=True)
    check(all(len(rows) == verified["n"] for rows in records.values()), "Lost paired outcomes")
    return dict(scope="wiring" if smoke else "paired_guarded_development_forks", selection=key, audit=checks,
                records=records, summary={m: compare(r, design) for m, r in records.items()})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", type=Path)
    p.add_argument("--prefix", type=Path)
    p.add_argument("--selection")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    check((args.smoke is None) == (args.prefix is None), "Inconsistent smoke input")
    folder = args.smoke or run.OUTPUT
    key = sha256_file(folder/"design.json") if args.smoke else args.selection
    result = audit(folder, args.prefix or run.run.OUTPUT, key, bool(args.smoke))
    path = folder/"summary.json"
    if path.exists() or args.verify:
        check(read(path) == result, "Changed G2 replay")
    else:
        write_json(path, result)
    for stream, summary in result["summary"].items():
        for method, stats in summary["changes"].items():
            print(stream, method, {k: v for k, v in stats.items() if k != "bounds"})


if __name__ == "__main__":
    main()
