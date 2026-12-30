"""Separate PushT physical forks for frozen and predictor-adapted Direct controllers."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gc
from hashlib import sha256
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, executed, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from analysis.mqr_jepa_visual_failures import snapshot
from experiments import mqr_jepa_camera_data as camera
from experiments import mqr_jepa_predictor_forecasts as forecast
from mqr.jepa.intact_predictor import direct_plan

fit, clips, e1 = forecast.fit, forecast.clips, forecast.e1
frames, enc = camera.frames, camera.enc
CACHE = clips.CACHE/"control"
OUT = clips.OUT/"control"
PANELS = ("validation", "replication")
PRIMARY = "multi_ring"
ARMS = ("frozen", "shrink", "single_ring", PRIMARY, "multi_last", "multi_gru", "multi_commuting",
        "multi_sum", "multi_linear", "multi_no_actor", "multi_no_motion",
        "multi_ring_swap", "multi_ring_reset", "multi_ring_current", "multi_ring_off",
        "project_frozen_plain", "project_frozen_reg", "project_ring_plain", "project_ring_reg",
        "project_linear_plain", "project_linear_reg", "project_ring_reg_no_projection",
        "project_ring_reg_no_prediction")


def versions() -> dict:
    files = (Path(__file__), Path(frames.__file__), Path(enc.__file__), Path(camera.__file__),
             Path(camera.actor.__file__), ROOT/"mqr/jepa/intact_predictor.py",
             ROOT/"analysis/mqr_jepa_predictor_control_protocol.md", ROOT/"analysis/mqr_jepa_visual_failures.py",
             ROOT/"analysis/mqr_jepa_intact_guarded.py", ROOT/"test_mqr_jepa_predictor_control.py",
             ROOT/"analysis/mqr_jepa_predictor_control.py", ROOT/"analysis/mqr_jepa_predictor_content.py",
             ROOT/"test_mqr_jepa_predictor_control_audit.py")
    return {**forecast.versions(), **{str(f.relative_to(ROOT)): e1.sha256_file(f) for f in files}}


def baseline(key: str, meta: dict) -> dict:
    folder = frames.DEV/frames.PANELS[meta["panel"]][0]
    path = folder/f"{key}-direct.json"
    check(meta["panel"] in PANELS and meta["direct"] == e1.sha256_file(path), "Changed Direct")
    return read(path)


def coverage(table: dict, windows: list) -> dict:
    """Validate source isolation by episode, including the independent readout partition."""
    seen = {x[0] for x in windows}
    check(len(seen) == len(windows) == 4852 and len(table) == 54, "Different source panel")
    coverage = {}
    for panel in PANELS:
        included = set()
        for key, meta in table.items():
            if meta["panel"] == panel:
                included.update(s for s, _ in baseline(key, meta)["starts"])
        check(len(included) == 600 and not seen.intersection(included), "Overlapping forecast/control origin")
        seen.update(included)
        coverage[panel] = sorted(included)
    return coverage


def simulate(item: tuple) -> tuple:
    """Execute 25 or 50 real commands. Return a new RGB only at a live planning boundary."""
    from stable_worldmodel.envs.pusht.env import PushT

    (start, target), seed, actions = item
    check(actions.shape in ((25, 2), (50, 2)) and actions.dtype == np.float32
          and np.isfinite(actions).all(), "Bad physical command")
    env = PushT()
    try:
        states = np.empty((len(actions)+2, 10), dtype="<f8")
        env.reset(seed=seed)
        states[0] = snapshot(env)
        env._set_state(start)
        env._set_goal_state(target)
        states[1] = snapshot(env)
        for t, command in enumerate(actions, 1):
            _, _, end, trunc, _ = env.step(command)
            check(not trunc, "Unexpected truncated PushT")
            states[t+1] = snapshot(env)
            if end:
                states[t+2:] = states[t+1]
                return t, True, states, None
        return len(actions), False, states, env.render().copy() if len(actions) == 25 else None
    finally:
        env.close()


def issue(first: np.ndarray, second: np.ndarray, slots: np.ndarray, stops: np.ndarray) -> np.ndarray:
    """Assemble [N,50,2] physical commands, zero-padded strictly after each terminal."""
    n = len(first)
    check(first.shape == (n, 25, 2) and second.shape == (len(slots), 25, 2)
          and first.dtype == second.dtype == np.float32 and np.isfinite(first).all()
          and np.isfinite(second).all() and stops.shape == (n,) and np.issubdtype(stops.dtype, np.integer)
          and np.issubdtype(slots.dtype, np.integer) and np.array_equal(slots, np.flatnonzero(stops > 25))
          and (stops >= 1).all() and (stops <= 50).all(), "Invalid replan slots or step count")
    sent = np.zeros((n, 50, 2), dtype=np.float32)
    sent[:, :25] = first
    sent[slots, 25:] = second
    sent[np.arange(50)[None, :] >= stops[:, None]] = 0.
    return sent


@torch.inference_mode()
def solve(model, net, spec, processor, scaler, rgb: np.ndarray, goal: np.ndarray,
          preceding: np.ndarray) -> tuple[dict, np.ndarray]:
    """No simulator state, outcomes, slot numbers or previous plan latents enter this function."""
    n = len(rgb)
    check(goal.shape == rgb.shape == (n, 224, 224, 3) and rgb.dtype == goal.dtype == np.uint8
          and preceding.shape == (n, 5, 2) and preceding.dtype == np.float32 and n > 0,
          "Invalid planner input")
    info = {k: processor._prepare_info({"pixels": a[:, None]})["pixels"]
            for k, a in (("pixels", rgb), ("goal", goal))}
    info["action"] = torch.from_numpy(scaler.transform(preceding.reshape(-1, 2)).reshape(n, 1, 10))
    counts, hooks = camera.actor.budget(model)
    try:
        record = direct_plan(model, net, info, method=spec.intervention, projector=spec.projector)
    finally:
        for handle in hooks:
            handle.remove()
    check(tuple(map(len, counts.values())) == (2, 5, 5, 11)
          and [v[0][1] for v in counts["predictor"]] == [1, 2, 3, 3, 3]
          and model.last_direct_diagnostics["candidate_sequences"] == 0, "Non-Direct call budget")
    path = torch.cat((record.start[:, None], record.goal[:, None], record.prediction), dim=1)
    commands = record.actions.cpu().numpy()
    check(commands.shape == (n, 5, 10) and commands.dtype == np.float32 and np.isfinite(commands).all()
          and torch.isfinite(path).all(), "Invalid model output")
    return dict(rgb=digest(rgb), goal=digest(goal), preceding=digest(preceding),
                inputs={k: e1.array_digest(a) for k, a in info.items()}, calls=counts,
                plan=digest(commands), latent=e1.array_digest(path)), commands


def fork(solver, source: tuple, draw: int, stats: np.ndarray, pool) -> tuple[dict, dict]:
    """Reset every branch independently. Only its own surviving slots can supply t25 input."""
    start, goal, private, history = source
    n = len(private)
    one, first = solver(start, goal, history)
    a = inverse_transform(first, stats)
    stage = list(pool.map(simulate, [(s, draw+i, a[i]) for i, s in enumerate(private)], chunksize=3))
    slots = np.array([i for i, r in enumerate(stage) if not r[1]], dtype=np.int64)
    states = np.stack([r[2] for r in stage], 1)
    check(all((r[3] is None) == r[1] for r in stage), "Missing or post-stop observation")
    stops = np.array([r[0] for r in stage], dtype=np.int64)
    ok = np.array([r[1] for r in stage], dtype=bool)
    final = states[-1].copy()
    calls = [one]
    second = np.empty((0, 5, 10), dtype=np.float32)
    if len(slots):
        live = np.stack([stage[i][3] for i in slots])
        two, second = solver(live, goal[slots], a[slots, -5:].copy())
        calls.append(two)
        both = inverse_transform(second, stats)
        work = [(private[i], draw+int(i), np.concatenate((a[i], both[j]))) for j, i in enumerate(slots)]
        for i, (stop, success, physical, _) in zip(slots, pool.map(simulate, work, chunksize=2), strict=True):
            check(stop > 25 and np.array_equal(states[:, i], physical[:27]), "Fork prefix changed on resume")
            stops[i], ok[i], final[i] = stop, success, physical[-1]
    sent = issue(a, inverse_transform(second, stats) if len(slots) else np.empty_like(a[:0]), slots, stops)
    check((ok | (stops == 50)).all() and n == len(stops), "Bad terminal condition")
    fields = dict(first=first, second=second, slots=slots, stops=stops, success=ok,
                  sent=sent, prefix=states, final=final)
    return dict(calls=calls), fields


def check_baseline(reference: dict, meta: dict, arrays: dict) -> None:
    trace = reference["trace"]
    steps = arrays["stops"]
    check(steps.tolist() == trace["live_steps"] and arrays["success"].tolist() == reference["episode_successes"]
          and arrays["slots"].tolist() == np.flatnonzero(steps > 25).tolist(), "Changed Direct outcomes")
    sent = executed(reference)
    for i, n in enumerate(steps):
        check(np.array_equal(sent[:n, i], arrays["sent"][i, :n]), "Baseline delivery changed")
    for a, b in zip(meta["calls"], trace["solver_calls"], strict=True):
        check(a["inputs"] == b["inputs"] and a["plan"] == b["plan_sha256"], "Baseline solver drift")
    rec = reference["paired_reset"]
    expected = [rec["reset_sha256"], rec["restored_sha256"], *rec["physical_prefix"]]
    check([sha256(a.tobytes()).hexdigest() for a in arrays["prefix"][:len(expected)]] == expected,
          "Different upstream simulator trajectory")


def prefix_checks(name: str, current: dict, base: dict, original: dict | None) -> None:
    """Honor invariants on equal-input solves. New survival masks need not match the baseline."""
    check(np.array_equal(current["prefix"][:2], base["prefix"][:2]), "Unmatched initial physical states")
    spec = forecast.VARIANTS[name]
    trained = fit.RECIPES.get(spec.trained)
    if not spec.projector or trained is None or not trained.projector:
        check(np.array_equal(current["first"][:, 0], base["first"][:, 0])
              and np.array_equal(current["prefix"][:7], base["prefix"][:7]), "Premature predictor effect")
    if name == "multi_ring_swap":
        check(original is not None and np.array_equal(current["first"][:, :3], original["first"][:, :3])
              and np.array_equal(current["prefix"][:17], original["prefix"][:17]), "Premature exchange effect")
    if name == "multi_ring_off":
        check(all(digest(current[k]) == digest(v) for k, v in base.items()), "Disable did not restore Direct")


def replan_check(name: str, receipt: dict, current: dict, records: dict, base: dict, original: dict | None) -> None:
    """Compare replan prefixes only for identical ordered slots and whole-batch inputs."""
    spec = forecast.VARIANTS[name]
    trained = fit.RECIPES.get(spec.trained)
    if len(receipt["calls"]) == 1 or (spec.projector and trained and trained.projector):
        return
    comparators = [("frozen", base, 1)]
    if name == "multi_ring_swap":
        comparators.append((PRIMARY, original, 3))
    for ref, arrays, count in comparators:
        if ref == name or not np.array_equal(current["slots"], arrays["slots"]):
            continue
        if receipt["calls"][1]["inputs"] == records[ref]["receipt"]["calls"][1]["inputs"]:
            check(np.array_equal(current["second"][:, :count], arrays["second"][:, :count]),
                  "Changed second prefix on identical inputs")


def design(table: dict, windows: list, gpu: str) -> dict:
    from stable_worldmodel.envs.pusht import env

    return dict(gpu=gpu, arms=list(ARMS), methods={m: asdict(forecast.VARIANTS[m]) for m in ARMS},
                scope="older PushT development, separate native simulator per rollout",
                simulator=version("stable-worldmodel"), environment=e1.sha256_file(Path(env.__file__)),
                sources=coverage(table, windows), table=table, code=versions(), primary=PRIMARY)


def pilot_networks() -> dict:
    return {name: fit.pf.PredictorFusion(mode).requires_grad_(False).eval().to(fit.DEVICE)
            for name, mode in (("frozen", "frozen"), (PRIMARY, "ring"), ("shrink", "shrink"))}


def collect(model, nets: dict, processor, scaler, archive, pool, key: str, meta: dict, arms: tuple,
            verify: bool, pilot: bool) -> dict:
    row = baseline(key, meta)
    source = camera.inputs(archive, row["starts"])
    stats = np.stack([scaler.mean_, scaler.scale_])
    check(digest(source[-1]) == row["trace"]["initial_history_sha256"]
          and digest(stats) == row["trace"]["action_statistics_sha256"], "Unmatched Direct preprocessing")
    records = {}
    base = original = None
    for name in arms:
        spec = forecast.VARIANTS[name]
        net = nets[spec.trained]

        def solver(x, goal, previous):
            return solve(model, net, spec, processor, scaler, x, goal, previous)

        receipt, arrays = fork(solver, source, meta["draw"], stats, pool)
        if name == "frozen":
            base = arrays
            check_baseline(row, receipt, base)
        if name == PRIMARY:
            original = arrays
        prefix_checks(name, arrays, base, original)
        replan_check(name, receipt, arrays, records, base, original)
        check(receipt["calls"][0]["inputs"] == row["trace"]["solver_calls"][0]["inputs"],
              "Unmatched initial inputs")
        if name == "multi_ring_off" or (pilot and name == PRIMARY):
            check(receipt == records["frozen"]["receipt"]
                  and all(digest(base[k]) == digest(arrays[k]) for k in arrays),
                  "No-op model failed to restore the full baseline")
        if pilot and name == "shrink":
            check(not np.array_equal(base["sent"], arrays["sent"])
                  and not np.array_equal(base["prefix"], arrays["prefix"]), "Inactive fork")
        info = dict(receipt=receipt)
        if not pilot:
            info["arrays"] = fit.retain(CACHE/key/(name+".npz"), arrays, verify)
            # An interrupted cell can only be replayed under the same design.
            clips.save(OUT/key/(name+".json"), info, verify)
        records[name] = info
        print("Committed physical" if not verify else "Replayed physical", key, name, flush=True)
    return dict(arms=records, scale=stats.tolist(), origins=row["starts"])


@torch.inference_mode()
def run(verify: bool, pilot: bool, workers: int) -> None:
    gpu = e1.bind_gpu()
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    check(1 <= workers <= 12 and not (pilot and verify), "Invalid replay configuration")
    table = frames.groups()
    if pilot:
        windows, _ = forecast.tokens.records()
        coverage(table, windows["windows"])
        receipt = read(forecast.tokens.OUT)
        arms = ("frozen", PRIMARY, "multi_ring_off", "shrink")
    else:
        receipt, _, windows = forecast.training()
        spec = design(table, windows["windows"], gpu)
        clips.save(OUT/"design.json", spec, verify)
        arms = ARMS
    _, processor = forecast.tokens.preprocess()
    cells = {}
    with h5py.File(clips.SOURCE, "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        scalers = enc.scaling(archive, table)
        for w in TRAIN:
            model = fit.checkpoint(w, receipt["weights"][str(w)])
            nets = pilot_networks() if pilot else forecast.networks(w)
            base = fit.hashes(model)
            frozen = {name: fit.hashes(net) for name, net in nets.items()}
            for key, meta in sorted(table.items()):
                if meta["weight"] != w or meta["panel"] not in PANELS:
                    continue
                check(baseline(key, meta)["checkpoint"]["sha256"] == receipt["weights"][str(w)]["weights"],
                      "Unpaired model weights")
                cells[key] = collect(model, nets, processor, scalers[meta["panel"]], archive, pool,
                                     key, meta, arms, verify, pilot)
                check(fit.hashes(model) == base and frozen == {name: fit.hashes(net) for name, net in nets.items()},
                      "Control evaluation changed network state")
                if pilot:
                    print("Checked physical wiring", key, flush=True)
                    return
            del model, nets
            gc.collect()
            torch.cuda.empty_cache()
    check(len(cells) == 36 and all(set(c["arms"]) == set(ARMS) for c in cells.values())
          and spec == design(frames.groups(), windows["windows"], gpu), "Incomplete or changed control test")
    clips.save(OUT/"receipts.json", dict(design=e1.sha256_file(OUT/"design.json"), cells=cells), verify)
    print("Verified physical forks", len(cells), len(arms), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.verify, args.pilot, args.workers)
