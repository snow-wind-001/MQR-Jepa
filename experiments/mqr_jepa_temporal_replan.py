"""Native second solves and exact-prefix feedback interventions for the four visual tasks."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, TRAIN, check, digest, executed, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_actor_control as monitor
from experiments import mqr_jepa_staged_clear as rows
from experiments import mqr_jepa_temporal_prefix as prior
from mqr.jepa import temporal_control as policy

e1, kernel, clips, sha = prior.e1, prior.kernel, prior.clips, prior.sha
trust, ARMS = policy.trust, policy.VARIANTS
OUT, CACHE = prior.OUT/"replan", prior.CACHE/"replan"
PRIMARY = "ring"


def grid(scope: str, pilot: bool) -> list:
    if scope == "nvidia":
        return [("reacher", w) for w in (TRAIN[:1] if pilot else TRAIN)]
    return prior.cells(scope, pilot)


def parent(scope: str, pilot: bool) -> tuple:
    """The native Reacher cameras share the first observation and action record."""
    scope0 = "planar" if scope == "nvidia" else scope
    pilot0 = pilot and scope == "planar"
    folder, cache = prior.root(scope0, pilot0)
    manifest = read(folder/"submitted.json")
    check(manifest["design"] == sha(folder/"design.json"), "Unpinned prefix")
    files = ["design", "submitted"]
    if not pilot0:
        for name in ("submitted", "outcomes"):
            receipt = folder/(name+".verified.json")
            check(read(receipt) == {"record":sha(folder/(name+".json"))}, "Unverified prefix "+name)
            files.append(name+".verified")
        files.append("outcomes")
        check(read(folder/"outcomes.json")["source"] == sha(folder/"submitted.json"),
              "Prefix and certificate disagree")
    return cache, manifest["batches"], {n:sha(folder/(n+".json")) for n in files}


def design(gpu: str, scope: str, pilot: bool) -> dict:
    paths = [Path(__file__), Path(policy.__file__), Path(monitor.__file__), Path(rows.__file__),
             Path(kernel.live.__file__), Path(kernel.native.__file__),
             ROOT/"test_mqr_jepa_temporal_control.py", ROOT/"test_mqr_jepa_temporal_replan.py",
             ROOT/"analysis/mqr_jepa_temporal_replan_protocol.md",
             ROOT/"analysis/mqr_jepa_temporal_replan.py", ROOT/"analysis/mqr_jepa_temporal_prefix.py",
             ROOT/"experiments/mqr_jepa_temporal_prefix.py", ROOT/"analysis/mqr_jepa_temporal_reference.py",
             ROOT/"mqr/jepa/temporal_trust.py", ROOT/"analysis/mqr_jepa_kernel_adjoint.py",
             ROOT/"analysis/mqr_jepa_kernel_reference.py", ROOT/"experiments/mqr_jepa_predictor_tokens.py"]
    _, _, source = parent(scope, pilot)
    if scope == "nvidia":
        for task,w in grid(scope, pilot):
            paths.extend(prior.files(task, w, True))
    specification = prior.design(gpu, "cube" if scope == "cube" else "planar", pilot and scope == "planar")
    check(all(sha(ROOT/k) == v for k,v in specification["code"].items()), "Current prefix code changed")
    prefix_root = prior.root("cube" if scope == "cube" else "planar", pilot and scope == "planar")[0]
    locked = read(prefix_root/"design.json")
    check(all(locked[k] == v for k,v in specification.items() if k != "runtime"),
          "Not the original first plan")
    if scope == "nvidia":
        renderer = kernel.live.native.backend.nvidia_card()
    else:
        check(locked["runtime"] == specification["runtime"], "Unregistered renderer")
        renderer = None
    return dict(grid=[list(x) for x in grid(scope, pilot)], scope=scope, gpu=gpu, renderer=renderer,
                runtime=specification["runtime"], prefix=source, primary=PRIMARY,
                arms={k:asdict(v) for k,v in ARMS.items()},
                code={str(p.relative_to(ROOT)):sha(p) for p in paths})


def root(scope: str, pilot: bool) -> tuple:
    cache = CACHE/("pilot2" if pilot else "native")/scope
    return cache if pilot else OUT/scope, cache


def parent_rows(cache: Path, ledger: dict, batch: str, first: str) -> dict:
    return {k:clips.load(cache/batch/first/(k+".npy"), v)
            for k,v in ledger[batch][first].items() if k in ("actions", "hits", "stops", "positions")}


def view(task: str, archive, starts: list):
    return rows.selected(archive, starts) if task == "pusht" else archive


def frames(archive, origins: list, shift: int) -> np.ndarray:
    check(shift in (0,25), "Only origin and goal are available")
    return np.stack([archive["pixels"][int(np.asarray(archive["ep_offset"][e]).item())+t+shift]
                     for e,t in origins])


def scaler_from(stats: np.ndarray):
    from sklearn.preprocessing import StandardScaler
    check(stats.ndim == 2 and stats.shape[0] == 2 and stats.shape[1] in (2, 5)
          and np.isfinite(stats).all() and (stats[1] > 0).all(), "Wrong action normalizer")
    processor = StandardScaler()
    processor.mean_, processor.scale_ = stats.copy()
    processor.n_features_in_ = stats.shape[1]
    return processor


def processor(evaluator, stats: np.ndarray):
    transform = evaluator.img_transform(SimpleNamespace(eval=SimpleNamespace(img_size=224)))
    return evaluator.swm.policy.BasePolicy(
        transform={"pixels":transform, "goal":transform},
        process={"action":evaluator.BlockStandardScaler(scaler_from(stats))})


def input_batch(pre, rgb: np.ndarray, target: np.ndarray, history: np.ndarray) -> dict:
    b = len(rgb)
    check(b > 0 and rgb.shape == target.shape == (b,224,224,3) and rgb.dtype == target.dtype == np.uint8
          and history.shape[:2] == (b,5) and history.ndim == 3 and history.shape[-1] in (2,5)
          and history.dtype == np.float32 and np.isfinite(history).all(), "Invalid live inputs")
    info = pre._prepare_info(dict(pixels=rgb[:, None], goal=target[:, None], action=history.reshape(b,1,-1)))
    check(all(x.is_contiguous() for x in info.values()), "Unexpected image or history layout")
    return info


def observed(model, info: dict, backward: bool) -> tuple:
    """Run upstream Direct exactly once and retain the predictor graph only for action interventions."""
    model.interpolate_pos_encoding = True
    counts, hooks = monitor.budget(model)
    capture = kernel.live.Capture(model, backward)
    try:
        path, target, nominal = capture(info, horizon=5)
    finally:
        for h in hooks:
            h.remove()
    check(tuple(map(len, counts.values())) == (2, 5, 5, 11)
          and [a[0][1] for a in counts["predictor"]] == [1, 2, 3, 3, 3]
          and model.last_direct_diagnostics["candidate_sequences"] == 0, "Changed model budget")
    seen = torch.cat((path.start[:, None], target[:, None], path.prediction.detach()), 1)
    source = dict(seen=seen.cpu().numpy(), nominal=nominal.detach().cpu().numpy())
    log = dict(inputs={k:e1.array_digest(x) for k,x in info.items()}, calls=counts)
    return source, log, path, target, capture.leaves


def tensor_path(seen: np.ndarray, commands: np.ndarray, device: str) -> trust.Path:
    z = torch.as_tensor(seen, device=device)
    return trust.Path(z[:, 0], z[:, 2:], torch.as_tensor(commands, device=device))


def controls(old: trust.Path, first: str, slots: list, live: tuple,
             arms: dict = ARMS) -> dict:
    """Reuse one nominal graph per actual prefix. Every second solve is a separate VJP."""
    path, goal, leaves = live
    subset = [(k,v) for k,v in arms.items() if v.first == first]
    check(bool(subset), "Missing downstream control")
    proposals = {}
    for j,(name,variant) in enumerate(subset):
        episode = policy.store(old, variant)
        revised = policy.decide(path, goal, leaves, variant, previous=episode, slots=slots,
                                retain_graph=j+1 != len(subset))
        item = dict(actions=path.command) if revised is None else revised._asdict()
        proposals[name] = {k:v.detach().cpu().numpy() for k,v in item.items()}
    return proposals


def same_path(x: np.ndarray, y: np.ndarray, task: str) -> bool:
    if x.shape != y.shape or not x.size or not np.isfinite(x).all() or not np.isfinite(y).all():
        return False
    return bool(np.abs(x-y).max() <= (1.e-8 if task == "cube" else 0.))


def boundary(env, archive, base: dict, submitted: dict, stats: np.ndarray) -> tuple:
    task = base["task"]
    a = inverse_transform(submitted["actions"], stats)
    slots = np.flatnonzero(~submitted["hits"]).tolist()
    rgb = []
    for i in slots:
        initial = prior.initial(task, archive, base["starts"][i])
        ok, path = prior.execute(env, task, initial, base["eval_seed"], i, a[i])
        check(not ok and len(path) == 25 and submitted["stops"][i] == 25
              and same_path(path, submitted["positions"][i], task), "Replanning prefix drift")
        rgb.append(env.render().copy())
    return slots, a, np.stack(rgb) if rgb else np.empty((0, 224, 224, 3), dtype=np.uint8)


def delivered(first: np.ndarray, live: list, second: np.ndarray, stops: np.ndarray) -> np.ndarray:
    """Concatenate physical actions only until the native terminal, excluding unissued plan tails."""
    n, length, d = first.shape
    check(length == 25 and d in (2,5) and second.shape == (len(live), 25, d)
          and first.dtype == second.dtype == np.float32 and first.size > 0
          and np.isfinite(first).all() and np.isfinite(second).all()
          and stops.shape == (n,) and np.issubdtype(stops.dtype, np.integer)
          and np.all((stops > 0) & (stops <= 50))
          and live == np.flatnonzero(stops > 25).tolist(), "Post-terminal or missing action")
    sent = np.zeros((n,50,d), dtype=np.float32)
    sent[:, :25] = first
    sent[live, 25:] = second
    sent[np.arange(50)[None] >= stops[:, None]] = 0.
    return sent


def complete(env, archive, base: dict, stats: np.ndarray, submitted: dict, slots: list,
             first: np.ndarray, blocks: np.ndarray) -> dict:
    task = base["task"]
    stops, hits = submitted["stops"].copy(), submitted["hits"].copy()
    trace = np.pad(submitted["positions"], ((0,0),(0,25),(0,0)), mode="edge")
    after = inverse_transform(blocks, stats) if slots else np.empty_like(first[:0])
    for i, commands in zip(slots, after, strict=True):
        initial = prior.initial(task, archive, base["starts"][i])
        hit, path = prior.execute(env, task, initial, base["eval_seed"], i, np.vstack((first[i], commands)))
        check(len(path)>25 and same_path(path[:25], trace[i,:25], task)
              and (hit or len(path)==50), "Branch no longer matches its prefix")
        stops[i], hits[i] = len(path), hit
        trace[i] = np.pad(path, ((0,50-len(path)),(0,0)), mode="edge")
    commands = delivered(first, slots, after, stops)
    return dict(hits=hits, stops=stops, positions=trace, sent=commands)


def check_direct(base: dict, second: dict, slots: list, live: dict, log: dict, facts: dict) -> None:
    """Check that changed grouping, dtype or camera cannot silently change Direct."""
    trace = base["trace"]
    calls = trace["solver_calls"]
    check(len(calls) == 1+bool(slots) and facts["hits"].tolist() == base["episode_successes"]
          and facts["stops"].tolist() == trace["live_steps"], "Changed Direct outcome")
    if slots:
        check(calls[1]["slots"] == slots and calls[1]["inputs"] == log["inputs"]
              and calls[1]["plan_sha256"] == digest(live["nominal"])
              and second["sha256"] == digest(live["seen"]), "Different second Direct solve")
    actual = executed(base)
    for i,t in enumerate(trace["live_steps"]):
        check(np.array_equal(actual[:t, i], facts["sent"][i,:t]), "Changed Direct actions")

def write_case(dest: Path, log: dict, rows: dict, task: str, verify: bool,
               saved: dict | None, repeated: dict) -> dict:
    result = dict(log=log, arrays={})
    for label,data in rows.items():
        sig = result["arrays"][label] = {}
        for field,arr in data.items():
            path = dest/label/(field+".npy")
            if verify and task == "cube" and field == "positions":
                old = saved["arrays"][label][field]
                repeated[label] = prior.repeat_positions(path, arr, old)
                sig[field] = old
            else:
                sig[field] = clips.array(path, arr, verify)
    return result


def branch(model, env, archive, base: dict, stats: np.ndarray, pre, old: trust.Path,
           first: str, submitted: dict, *, arms: dict = ARMS) -> tuple:
    """Collect only live second-solve inputs, per-method plans, and native outcomes."""
    slots, commands, rgb = boundary(env, archive, base, submitted, stats)
    active = {k:v for k,v in arms.items() if v.first == first}
    live = {}
    log = dict(slots=slots, inputs={}, calls={})
    if slots:
        origins = [base["starts"][i] for i in slots]
        target = frames(archive, origins, 25)
        history = commands[slots, -5:].copy()
        inputs = input_batch(pre, rgb, target, history)
        backward = any(v.second != "direct" for v in active.values())
        data, diag, *raw = observed(model, inputs, backward)
        log.update(diag)
        live.update(data, rgb=rgb, target=target, history=history)
        plans = controls(old, first, slots, tuple(raw), active)
    else:
        plans = {k:dict(actions=submitted["actions"][:0]) for k in active}
    for name, proposal in plans.items():
        proposal.update(complete(env, archive, base, stats, submitted, slots, commands, proposal["actions"]))
    return log, dict(live=live, **plans)


def obtain(args) -> None:
    gpu = e1.bind_gpu()
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    scope = args.scope
    folder, cache = root(scope, args.pilot)
    first_cache, ledger, _ = parent(scope, args.pilot)
    config = design(gpu, scope, args.pilot)
    clips.save(folder/"design.json", config, args.verify)
    file = folder/"submitted.json"
    submitted = dict(design=sha(folder/"design.json"), batches={})
    before = read(file)["batches"] if args.verify else {}
    repeats = {}
    with sdpa_kernel_context("math"):
        for task,w in grid(scope, args.pilot):
            base, stats, seen, u = prior.starts(task, w, scope == "nvidia")
            identity = read(prior.files(task, w, scope == "nvidia")[1])["trace"]["identity_latents"]
            if scope == "nvidia":
                standard = prior.starts(task, w)
                check(base["starts"] == standard[0]["starts"] and
                      all(np.array_equal(x,y) for x,y in zip((stats,seen,u),standard[1:],strict=True)),
                      "Changed initial observations under a different renderer")
            key = kernel.name(task,w,base["eval_seed"])
            results = submitted["batches"][key] = {}
            old = tensor_path(seen, u, "cuda")
            pre = processor(evaluator, stats)
            with kernel.load_model(evaluator, task, w) as model, prior.simulator(task) as env, \
                    h5py.File(clips.HOME/"datasets"/(TASKS[task]+".h5"), "r", swmr=True) as source:
                archive = view(task, source, base["starts"])
                for first in prior.ARMS:
                    previous = parent_rows(first_cache, ledger, key, first)
                    log, arrays = branch(model, env, archive, base, stats, pre, old, first, previous)
                    if first == "direct":
                        check_direct(base, identity[-1], log["slots"], arrays["live"], log, arrays[first])
                    latest = {}
                    results[first] = write_case(cache/key/first, log, arrays, task, args.verify,
                                                before[key][first] if args.verify else None, latest)
                    if latest:
                        repeats.setdefault(key, {})[first] = latest
                    print("Submitted temporal replan", key, first, flush=True)
            del old, model
            torch.cuda.empty_cache()
    check(config == design(gpu, scope, args.pilot), "Sources changed during replay")
    clips.save(file, submitted, args.verify)
    if args.verify:
        if repeats:
            clips.save(folder/"cube_positions.json", repeats, False)
        clips.save(folder/"submitted.verified.json", {"record":sha(file)}, False)
    print("Verified temporal replan", scope, len(submitted["batches"]), len(ARMS), flush=True)


def options(description: str):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--scope", choices=("planar", "cube", "nvidia"), default="planar")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--verify", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    obtain(options(__doc__))
