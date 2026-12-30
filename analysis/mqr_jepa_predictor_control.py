"""Replay every predicted PushT action, physical stop and own replan image for 23 branches."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_predictor_content import contrast
from experiments import mqr_jepa_predictor_control as run

forecast, fit, e1, frames = run.forecast, run.fit, run.e1, run.frames
OUT = run.OUT/"outcomes.json"


def status(state: np.ndarray, goal: np.ndarray) -> tuple[bool, np.ndarray]:
    """Original PushT condition uses both agent and object position in one four-vector."""
    errors = state[:4]-goal[:4]
    angle = abs(state[4]-goal[4])
    yaw = min(angle, 2*np.pi-angle)
    return bool(errors@errors < 400. and yaw < np.pi/9.), np.array([
        np.linalg.norm(errors[:2]), np.linalg.norm(errors[2:]), yaw], dtype=float)


def play(item: tuple) -> tuple:
    """Replay only issued commands, re-derive the first acceptable frame from raw state."""
    from stable_worldmodel.envs.pusht.env import PushT

    initial, goal, seed, sent, success = item
    env = PushT()
    try:
        def snapshot():
            return (*env.agent.position, *env.agent.velocity, *env.block.position, env.block.angle,
                    *env.block.velocity, env.block.angular_velocity)

        env.reset(seed=int(seed))
        history = [snapshot()]
        env._set_state(initial)
        env._set_goal_state(goal)
        history.append(snapshot())
        rgb = None
        check(1 <= len(sent) <= 50 and (len(sent) == 50 or success), "Early failure or extra step")
        for i, u in enumerate(sent, 1):
            x, _, end, trunc, _ = env.step(u)
            won, residual = status(x["state"], goal)
            check(not trunc and bool(end) == won == bool(i == len(sent) and success),
                  "Wrong PushT stopping decision")
            if i <= 25:
                history.append(snapshot())
            if i == 25 and not end:
                rgb = env.render().copy()
        history.extend([history[-1]]*(27-len(history)))
        return np.asarray(history, dtype="<f8"), np.array(snapshot()), residual, rgb
    finally:
        env.close()


def reconstruct(archive, starts: list) -> tuple:
    keys = archive["ep_offset"][:].reshape(-1)
    x, g, states = [], [], []
    prior = np.zeros((len(starts), 5, 2), dtype=np.float32)
    for i, (episode, t) in enumerate(starts):
        j = int(keys[episode])+t
        check(t >= 0 and t+25 < int(np.asarray(archive["ep_len"][episode]).item()), "Different episode")
        x.append(archive["pixels"][j])
        g.append(archive["pixels"][j+25])
        states.append((archive["state"][j], archive["state"][j+25]))
        if t:
            width = min(5, t)
            prior[i, -width:] = np.nan_to_num(archive["action"][j-width:j])
    return np.stack(x), np.stack(g), states, prior


@torch.inference_mode()
def verify_plan(model, net, spec, processor, scaler, x, goal, prior, record, submitted) -> np.ndarray:
    """Use the adapter's recurrence without Direct hooks. No input after t=0 or t=25."""
    check(digest(prior) == record["preceding"] and digest(x) == record["rgb"]
          and digest(goal) == record["goal"], "Foreign or missing observation")
    previous = scaler.transform(prior.reshape(-1, 2)).reshape(len(x), 1, 10)
    data = {k: processor._prepare_info({"pixels": a[:, None]})["pixels"]
            for k, a in (("pixels", x), ("goal", goal))}
    data["action"] = torch.as_tensor(previous)
    check({k: e1.array_digest(a) for k, a in data.items()} == record["inputs"], "Invalid input trace")
    visible = {k: a.to(fit.DEVICE) for k, a in data.items()}
    cls = []
    hook = model.projector.register_forward_pre_hook(lambda _, args: cls.append(args[0]))
    try:
        start = model.encode(dict(visible))["emb"][:, -1]
        target = model._encode_goal(visible)
    finally:
        hook.remove()
    check(len(cls) == 2, "Wrong number of images")
    if spec.projector and net.projection is not None:
        start = start + net.projection(cls[0])
        target = target + net.projection(cls[1])
    actual = net.plan(model, start, target, visible["action"][:, 0], method=spec.intervention)
    path = torch.cat((start[:, None], target[:, None], actual.prediction), 1)
    commands = actual.actions.cpu().numpy()
    check(digest(commands) == record["plan"] == digest(submitted)
          and e1.array_digest(path) == record["latent"], "Independent model rollout differs")
    count = record["calls"]
    check([len(count[k]) for k in ("encoder", "predictor", "intent_actor", "action_encoder")] == [2, 5, 5, 11]
          and [args[0][1] for args in count["predictor"]] == [1, 2, 3, 3, 3]
          and all(t[0] == len(x) for row in count.values() for args in row for t in args if t),
          "Inconsistent active batch or call budget")
    return scaler.inverse_transform(commands.reshape(-1, 2)).reshape(len(x), 25, 2)


def replay(model, net, spec, source: tuple, meta: dict, arrays: dict,
           processor, scaler, draw: int, pool) -> np.ndarray:
    x, goal, state, history = source
    issued, stops, won = (arrays[k] for k in ("sent", "stops", "success"))
    slots = np.flatnonzero(stops > 25)
    check(stops.shape == won.shape == (len(x),) and issued.shape == (len(x), 50, 2)
          and won.dtype == np.bool_ and issued.dtype == np.float32
          and np.array_equal(slots, arrays["slots"]) and len(meta["calls"]) == 1+bool(len(slots)),
          "Mismatched replan")
    raw = verify_plan(model, net, spec, processor, scaler, x, goal, history, meta["calls"][0], arrays["first"])
    tasks = []
    for i, (start, end) in enumerate(state):
        n = min(25, int(stops[i]))
        check(np.array_equal(issued[i, :n], raw[i, :n]) and not issued[i, stops[i]:].any(),
              "Wrong initial or extra commands")
        tasks.append((start, end, draw+i, issued[i, :stops[i]], won[i]))
    images, errors = [], []
    for i, (prefix, final, residual, img) in enumerate(pool.map(play, tasks, chunksize=3)):
        check(np.array_equal(prefix, arrays["prefix"][:, i]) and np.array_equal(final, arrays["final"][i])
              and (img is not None) == (stops[i] > 25), "Different states or survival")
        errors.append(residual)
        if img is not None:
            images.append(img)
    if len(slots):
        raw = verify_plan(model, net, spec, processor, scaler, np.stack(images), goal[slots],
                          issued[slots, 20:25].copy(), meta["calls"][1], arrays["second"])
        for pos, i in enumerate(slots):
            check(np.array_equal(issued[i, 25:stops[i]], raw[pos, :stops[i]-25]),
                  "Mismatched second plan or actual delivery")
    else:
        check(arrays["second"].shape == (0, 5, 10), "Phantom replan")
    return np.stack(errors)


def difference(x: dict, y: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First difference and sizes on the live intersection, excluding unissued commands."""
    if x["sent"].shape != y["sent"].shape:
        raise ValueError("Mismatched input shape")
    cut = np.minimum(x["stops"], y["stops"])
    dist = np.linalg.norm(x["sent"].astype(float)-y["sent"], axis=2)
    dist[np.arange(dist.shape[1])[None] >= cut[:, None]] = 0.
    first = np.where((dist > 0).any(1), (dist > 0).argmax(1)+1, 0)
    check(not (((x["success"] != y["success"]) | (x["stops"] != y["stops"])) & (first == 0)).any(),
          "Different termination without a physical command change")
    return first, dist.max(1), np.sqrt(np.square(dist).sum(1)/cut)


def rows(result: dict, residuals: dict, meta: dict, origins: list) -> list:
    records = [dict(weight=meta["weight"], draw=meta["draw"], slot=i, source=s, start=t, arms={})
               for i, (s, t) in enumerate(origins)]
    for name, data in result.items():
        baseline = result["frozen"]
        primary = result[run.PRIMARY]
        first, peak, rms = difference(data, baseline)
        when, effect, _ = difference(data, primary)
        for i, r in enumerate(records):
            stop = int(data["stops"][i])
            r["arms"][name] = dict(stop=stop, success=int(data["success"][i]),
                                     issued=digest(data["sent"][i, :stop]),
                                     first=int(first[i]), peak=float(peak[i]), rms=float(rms[i]),
                                     first_to_primary=int(when[i]), peak_to_primary=float(effect[i]),
                                     final_error=residuals[name][i].tolist())
    return records


def paired(data: list, arm: str, reference: str) -> dict:
    """Compare on the same origins in each weight, preserving the common-source correlation."""
    check(len(data) == 1800 and {r["weight"] for r in data} == set(TRAIN), "Different denominator")
    sorted_data = sorted(data, key=lambda r: (r["weight"], r["draw"], r["slot"]))
    coords = [(r["source"], r["start"], r["draw"], r["slot"]) for r in sorted_data]
    check(coords == coords[:600]*3 and len({v[0] for v in coords}) == 600
          and len({(r["weight"], r["draw"], r["slot"]) for r in data}) == 1800
          and all(sum(r["weight"] == w for r in data) == 600 for w in TRAIN), "Different source or slot")
    x, y = ([r["arms"][m] for r in sorted_data] for m in (arm, reference))
    success = np.array([t["success"] for t in x], dtype=int)
    stops = np.array([t["stop"] for t in x])
    other = np.array([t["success"] for t in y], dtype=int)
    diff = (success-other).reshape(len(TRAIN), -1)
    use = "" if reference == "frozen" else "_to_primary"
    first = np.array([t["first"+use] for t in x])
    peak = np.array([t["peak"+use] for t in x])
    check(all((n > 0) == (a["issued"] != b["issued"]) for n, a, b in zip(first, x, y, strict=True)),
          "Different issued actions or inconsistent digest")
    return dict(successes=int(success.sum()), by_weight=success.reshape(3, -1).sum(1).tolist(),
                weight_net=diff.sum(1).tolist(), rescued=int((diff == 1).sum()), harmed=int((diff == -1).sum()),
                changed=int((first > 0).sum()), above_1e_minus4=int((peak > 1.e-4).sum()),
                first_step={str(i): int((first == i).sum()) for i in np.unique(first)},
                peak_quantiles=np.quantile(peak, [.5, .9, .99, 1.]).tolist(),
                mean_rms_vs_frozen=float(np.mean([r["rms"] for r in x])),
                action_steps=int(stops.sum()), replan=int((stops > 25).sum()),
                early_successes=int(((stops <= 25) & (success > 0)).sum()),
                final_error=np.mean([r["final_error"] for r in x], axis=0).tolist(),
                contrast=contrast(diff))


def totals(records: list) -> dict:
    return {ref: {m: paired(records, m, ref) for m in run.ARMS}
            for ref in ("frozen", run.PRIMARY)}


def verify_cell(model, nets, processor, scaler, archive, pool, key: str, meta: dict,
                cell: dict, pilot: bool) -> list:
    row = run.baseline(key, meta)
    check(row["starts"] == cell["origins"] and np.array_equal(cell["scale"],
          np.stack([scaler.mean_, scaler.scale_])), "Changed starting conditions")
    source = reconstruct(archive, cell["origins"])
    values, ends = {}, {}
    for name in run.ARMS:
        info = cell["arms"][name]
        check(info == read(run.OUT/key/(name+".json")), "Changed receipt")
        arrays = fit.retrieve(run.CACHE/key/(name+".npz"), info["arrays"])
        if name == "frozen":
            run.check_baseline(row, info["receipt"], arrays)
        run.prefix_checks(name, arrays, values.get("frozen", arrays), values.get(run.PRIMARY))
        run.replan_check(name, info["receipt"], arrays, cell["arms"],
                         values.get("frozen", arrays), values.get(run.PRIMARY))
        spec = forecast.VARIANTS[name]
        ends[name] = replay(model, nets[spec.trained], spec, source, info["receipt"], arrays,
                            processor, scaler, meta["draw"], pool)
        values[name] = arrays
    check(values["frozen"]["slots"].tolist() == row["trace"]["solver_calls"][1]["slots"]
          if len(row["trace"]["solver_calls"]) == 2 else not len(values["frozen"]["slots"]),
          "Unexpected legacy survival set")
    return [] if pilot else rows(values, ends, meta, cell["origins"])


@torch.inference_mode()
def audit(verify: bool, workers: int, pilot: bool = False) -> None:
    gpu = e1.bind_gpu()
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    check(1 <= workers <= 12 and not (verify and pilot), "Invalid audit setting")
    table = frames.groups()
    receipt, _, windows = forecast.training()
    design = run.design(table, windows["windows"], gpu)
    stored = run.OUT/"receipts.json"
    inventory = read(stored)
    source = e1.sha256_file(stored)
    expected = {k for k, m in table.items() if m["panel"] in run.PANELS}
    check(design == read(run.OUT/"design.json") and inventory["design"] == e1.sha256_file(run.OUT/"design.json")
          and set(inventory["cells"]) == expected and len(expected) == 36
          and all(set(v["arms"]) == set(run.ARMS) for v in inventory["cells"].values()),
          "Missing or incorrect physical panel")
    _, processor = forecast.tokens.preprocess()
    records = {p: [] for p in run.PANELS}
    with h5py.File(run.clips.SOURCE, "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        scalers = run.enc.scaling(archive, table)
        for w in TRAIN:
            model = fit.checkpoint(w, receipt["weights"][str(w)])
            nets = forecast.networks(w)
            for key in sorted(expected):
                meta = table[key]
                if meta["weight"] != w:
                    continue
                data = verify_cell(model, nets, processor, scalers[meta["panel"]], archive, pool,
                                   key, meta, inventory["cells"][key], pilot)
                print("Checked physical cell", key, flush=True)
                if pilot:
                    return
                records[meta["panel"]].extend(data)
            del model, nets
            gc.collect()
            torch.cuda.empty_cache()
    check(e1.sha256_file(stored) == source and run.design(frames.groups(), windows["windows"], gpu) == design,
          "Changed physical inputs during audit")
    summary = {p: totals(data) for p, data in records.items()}
    passed = all(v["frozen"][run.PRIMARY]["contrast"]["mean"] > 0. for v in summary.values())
    files = (Path(__file__), ROOT/"analysis/mqr_jepa_predictor_content.py",
             ROOT/"test_mqr_jepa_predictor_control_audit.py")
    output = dict(receipts=source, design=inventory["design"], primary=run.PRIMARY,
                  code={str(p.relative_to(ROOT)): e1.sha256_file(p) for p in files},
                  records=records, summary=summary, positive_both=passed)
    run.clips.save(OUT, output, verify)
    print("Verified complete physical replay", len(records), sum(map(len, records.values())), flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--workers", type=int, default=6)
    mode = arg.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    args = arg.parse_args()
    audit(args.verify, args.workers, args.pilot)
