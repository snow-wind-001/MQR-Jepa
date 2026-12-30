"""Split real E1 development rollouts into signed prefixes, Direct replans and executions."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_cube_replay as paired
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_temporal_response as response
from experiments import mqr_jepa_waypoint as initial

fork, prior, clips, sha = response.fork, initial.prior, initial.clips, initial.sha
OUT, CACHE = initial.OUT / "control", initial.CACHE / "control"
ARMS = {"direct": None, **{name: name+"_protected" for name in initial.rule.METRICS},
        **{"raw_"+name: name+"_nominal" for name in initial.rule.METRICS}}
STAGES = ("reach", "act", "execute")
DESIGN = "06b02f42eaab4b7ee12a842d0a288059b8733c7de112bb13ca8427eaaf55c8eb"


def paths(args) -> tuple[Path, Path]:
    cache = CACHE / (f"pilot{args.pilot}" if args.pilot else "native") / args.scope
    return (cache if args.pilot else OUT / args.scope), cache


def checked(path: Path, pilot: bool = False) -> dict:
    if not pilot:
        check(read(path.with_suffix(".verified.json")) == {"record": sha(path)}, "Unsigned "+str(path))
    return read(path)


def source() -> dict:
    folder, _ = initial.paths(False)
    book = checked(folder / "submitted.json")
    tests = checked(folder / "checks.json")
    check(sha(folder / "design.json") == DESIGN == book["design"]
          and tests["submitted"] == sha(folder / "submitted.json")
          and tests["errors"].keys() == book["cells"].keys(), "Unapproved waypoint proposals")
    return book["cells"]


def design(args) -> dict:
    parent, _ = initial.paths(False)
    files = [Path(__file__), Path(fork.__file__), Path(response.__file__), Path(paired.__file__),
             Path(paired.cube.__file__), ROOT / "analysis/mqr_jepa_waypoint_control.py",
             ROOT / "analysis/mqr_jepa_waypoint_control_protocol.md",
             ROOT / "test_mqr_jepa_waypoint_control.py", ROOT / "analysis/mqr_jepa_temporal_table.py",
             ROOT / "analysis/mqr_jepa_temporal_replan.py", ROOT / "analysis/mqr_jepa_context.py",
             ROOT / "experiments/mqr_jepa_staged_clear.py", ROOT / "experiments/mqr_jepa_predictor_tokens.py",
             ROOT / "experiments/mqr_jepa_actor_control.py", parent / "submitted.json", parent / "checks.json"]
    env = prior.kernel.panel.environment()
    saved = read(parent / "design.json")
    check(env["gpu"] == saved["gpu"] and all(sha(ROOT / p) == v for p, v in saved["code"].items()),
          "Wrong GPU or proposal code")
    grid = fork.grid(args.scope, bool(args.pilot))
    renderer = None
    if args.scope == "nvidia":
        renderer = prior.kernel.live.native.backend.nvidia_card()
        for task, weight in grid:
            files.extend(prior.files(task, weight, True))
    for panel, signature in saved["layouts"].items():
        folder = initial.inputs(panel)[0]
        config = prior.design(env["gpu"], panel, False)
        original = read(folder / "design.json")
        if renderer is not None:
            config["runtime"] = original["runtime"]
        check(signature == sha(folder / "design.json") and original == config, "Changed first plan")
    return dict(code={str(p.relative_to(ROOT)):sha(p) for p in files}, first=DESIGN,
                scope=args.scope, pilot=args.pilot, runtime=env, renderer=renderer,
                grid=[list(pair) for pair in grid], arms=ARMS, primary="ring", stages=list(STAGES))


def inputs(scope: str, task: str, w: int) -> tuple:
    base, stats, seen, u = prior.starts(task, w, scope == "nvidia")
    if scope == "nvidia":
        other = prior.starts(task, w)
        check(other[0]["starts"] == base["starts"] and all(np.array_equal(a, b)
              for a, b in zip((stats, seen, u), other[1:], strict=True)), "Changed first inputs")
    return prior.kernel.name(task, w, base["eval_seed"]), base, stats, seen, u


def amended(u: np.ndarray, delta: np.ndarray | None) -> np.ndarray:
    """Add the precommitted five-block revision in the original actor's precision."""
    check(u.dtype == np.float32 and u.ndim == 3 and u.shape[1] == 5 and u.shape[2] in (10, 25)
          and len(u) and np.isfinite(u).all(), "Wrong original actor output")
    if delta is None:
        return u.copy()
    check(delta.shape == u.shape and delta.dtype == u.dtype and np.isfinite(delta).all()
          and np.linalg.norm(delta.reshape(len(u), 25, -1).astype(float), axis=2).max() <= .2000001,
          "Bad waypoint action revision")
    return u + delta


def first_plan(key: str, name: str, u: np.ndarray, signatures: dict) -> np.ndarray:
    field = ARMS[name]
    folder = initial.paths(False)[1] / key
    return amended(u, None if field is None else clips.load(folder / (field+".npy"), signatures[key][field]))


@contextmanager
def world(task: str, base: dict):
    import h5py
    import hdf5plugin  # noqa: F401

    with prior.simulator(task) as env, h5py.File(
            clips.HOME / "datasets" / (TASKS[task]+".h5"), "r", swmr=True) as archive:
        yield env, fork.view(task, archive, base["starts"])


def reach(env, archive, base: dict, stats: np.ndarray, plan: np.ndarray) -> tuple:
    first = dict(actions=plan)
    response.execute_first(env, archive, base, stats, first)
    slots, commands, rgb = fork.boundary(env, archive, base, first, stats)
    camera = {}
    if slots:
        camera = dict(rgb=rgb, target=fork.frames(archive, [base["starts"][i] for i in slots], 25),
                      history=commands[slots, 20:].copy())
    return dict(slots=slots), dict(first=first, camera=camera)


def act(model, pre, camera: dict) -> tuple:
    """Accept only the real RGB frames, the goal and the last five commands."""
    if not camera:
        return dict(inputs={}, calls={}), dict(proposal={})
    check(set(camera) == {"rgb", "target", "history"}, "Unexpected control inputs")
    info = fork.input_batch(pre, camera["rgb"], camera["target"], camera["history"])
    planned, signed, *_ = fork.observed(model, info, False)
    return signed, dict(proposal=planned)


def assemble(prefix: dict, proposal: dict) -> tuple:
    slots = prefix["log"]["slots"]
    rows = prefix["data"]
    live = {**rows["camera"], **proposal["data"]["proposal"]}
    check(bool(live) == bool(slots) and bool(proposal["log"]["calls"]) == bool(slots),
          "Wrong set of replanning slots")
    return rows["first"], dict(slots=slots, **proposal["log"]), live


def execute(env, archive, base: dict, stats: np.ndarray, first: dict, log: dict, live: dict) -> dict:
    """Restart all slots and stop at first native success. Only survivors receive a second action."""
    slots = log["slots"]
    before = inverse_transform(first["actions"], stats)
    u = live["nominal"] if slots else first["actions"][:0]
    after = inverse_transform(u, stats) if slots else before[:0]
    stops, hits, paths = [], [], []
    suffix = dict(zip(slots, after, strict=True))
    for i, origin in enumerate(base["starts"]):
        plan = np.vstack((before[i], suffix[i])) if i in suffix else before[i]
        task = base["task"]
        ok, trace = prior.execute(env, task, prior.initial(task, archive, origin), base["eval_seed"], i, plan)
        n = min(len(trace), 25)
        check(n == first["stops"][i] and bool(first["hits"][i]) == (ok and len(trace) <= 25)
              and (ok or len(trace) == 50) and fork.same_path(trace[:n], first["positions"][i, :n], task),
              "Different prefix or terminal")
        hits.append(ok)
        stops.append(len(trace))
        paths.append(np.pad(trace, ((0, 50-len(trace)), (0, 0)), mode="edge"))
    return dict(actions=u, sent=fork.delivered(before, slots, after, np.asarray(stops)),
                positions=np.stack(paths), stops=np.asarray(stops), hits=np.asarray(hits))


def read_stage(cache: Path, stage: str, record: dict) -> dict:
    data = {label:{f:clips.load(cache / stage / label / (f+".npy"), v) for f, v in fields.items()}
            for label, fields in record["arrays"].items()}
    return dict(log=record["log"], data=data)


def predecessors(folder: Path, stage: str, pilot: bool) -> dict:
    previous = {}
    for tag in STAGES[:STAGES.index(stage)]:
        item = checked(folder / (tag+".json"), pilot)
        check(item["design"] == sha(folder / "design.json")
              and item["previous"] == links(folder, previous), "Changed preceding phase")
        previous[tag] = item
    return previous


def links(folder: Path, previous: dict) -> dict:
    return {t:sha(folder / (t+".json")) for t in previous}


def submit(args) -> None:
    stage = args.stage
    gpu = stage == "act"
    if gpu:
        device = prior.e1.bind_gpu()
        import eval as evaluator
        from sdpa_policy import sdpa_kernel_context
    spec = design(args)
    if gpu:
        check(device == spec["runtime"]["gpu"], "Changed inference device")
    folder, cache = paths(args)
    clips.save(folder / "design.json", spec, args.verify or stage != "reach")
    old = predecessors(folder, stage, bool(args.pilot))
    signatures = source()
    record = dict(design=sha(folder / "design.json"), previous=links(folder, old), batches={})
    file = folder / (stage+".json")
    before = read(file)["batches"] if args.verify else {}
    cpu_cube = args.scope == "cube" and not gpu
    repeats = {}
    with paired.paired_reset() if cpu_cube else nullcontext() as resets, \
            sdpa_kernel_context("math") if gpu else nullcontext():
        for task, w in spec["grid"]:
            key, base, stats, seen, u = inputs(args.scope, task, w)
            rows = record["batches"][key] = {}
            if gpu:
                pre = fork.processor(evaluator, stats)
            with prior.kernel.load_model(evaluator, task, w) if gpu else world(task, base) as worker:
                for name in ARMS:
                    dest = cache / key / name
                    if stage == "reach":
                        log, arrays = reach(*worker, base, stats, first_plan(key, name, u, signatures))
                    else:
                        prefix = read_stage(dest, "reach", old["reach"]["batches"][key][name])
                        if gpu:
                            log, arrays = act(worker, pre, prefix["data"]["camera"])
                        else:
                            action = read_stage(dest, "act", old["act"]["batches"][key][name])
                            first, joint, live = assemble(prefix, action)
                            facts = execute(*worker, base, stats, first, joint, live)
                            if name == "direct":
                                capture = read(prior.files(task, w, args.scope == "nvidia")[1])
                                identity = capture["trace"]["identity_latents"][-1]
                                fork.check_direct(base, identity, joint["slots"], live, joint, facts)
                            log, arrays = {}, dict(outcome=facts)
                    delta = {}
                    rows[name] = fork.write_case(dest / stage, log, arrays, task, args.verify,
                                                 before[key][name] if args.verify else None, delta)
                    if delta:
                        repeats.setdefault(key, {})[name] = delta
                    print("Submitted waypoint control", stage, key, name, flush=True)
            del worker
            if gpu:
                torch.cuda.empty_cache()
    if cpu_cube:
        record["resets"] = resets
    check(spec == design(args) and signatures == source() and record["previous"] == links(folder, old),
          "Changed proposal or session")
    if repeats:
        clips.save(folder / (stage+"_positions.json"), repeats, False)
    initial.save(file, record, args.verify)
    print("Verified waypoint submissions", stage, args.scope, len(record["batches"]), len(ARMS), flush=True)


def options(doc: str, stages: tuple = STAGES):
    parser = argparse.ArgumentParser(description=doc)
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--scope", choices=("planar", "nvidia", "cube"), default="planar")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--pilot", type=int, default=0, choices=range(1, 100))
    return parser.parse_args()


if __name__ == "__main__":
    submit(options(__doc__))
