"""Run the registered visible marker on released E1 Direct with its unmodified solver budget."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_marker_gate as gate
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, executed, read

OUT = gate.OUT.parents[1] / "e1_marker"
CACHE = gate.CACHE.parents[1] / "marker_panel"
NAMES = gate.NAMES
sha = gate.sha


def setup(backend: str, approval: str) -> dict:
    from experiments import mqr_jepa_marker_live as live
    from experiments import mqr_jepa_marker_response as policy

    core = live.source.setup(backend)
    files = [Path(__file__), Path(gate.__file__), Path(live.__file__), Path(policy.__file__),
             Path(policy.sim.__file__), Path(policy.sim.cube.__file__), Path(policy.fit.__file__),
             Path(policy.net.__file__), Path(policy.inputs.__file__),
             ROOT / "mqr/jepa/marker_runtime.py", ROOT / "mqr/jepa/temporal_trust.py",
             ROOT / "mqr/jepa/orthogonal_innovation.py", ROOT / "analysis/mqr_jepa_marker_panel.py",
             ROOT / "analysis/mqr_jepa_marker_response.py", ROOT / "analysis/mqr_jepa_marker_live.py",
             ROOT / "analysis/mqr_jepa_marker_control.py", ROOT / "analysis/mqr_jepa_marker_diagnostics.md",
             ROOT / "analysis/mqr_jepa_marker_response_protocol.md",
             ROOT / "analysis/mqr_jepa_marker_panel_protocol.md", ROOT / "test_mqr_jepa_marker_panel.py"]
    fixed = {k: core[k] for k in ("backend", "source", "cells", "tasks", "weights", "draws", "workers")}
    check(NAMES == policy.NAMES, "Different interventions")
    return dict(**fixed, gate=approval, methods=list(NAMES), primary="ring", budget=50, first_affected=26,
                code={**core["code"], **{str(p.relative_to(ROOT)): sha(p) for p in files}})


def prepare(args: argparse.Namespace) -> tuple:
    """Development pilots and public trials have disjoint paths and independent entry conditions."""
    if args.pilot:
        check(args.pilot > 0 and not args.selection and args.phase != "freeze" and args.task in TASKS,
              "Invalid old development pilot")
        from experiments import mqr_jepa_temporal_world as parent
        _, _, spec = parent.specification(args.backend, args.task, args.pilot, "")
        out = CACHE / ("dev"+str(args.pilot)) / args.backend / args.task
        return out, out / "cache", spec
    # This line must precede all public inputs, evaluation imports and CUDA initialization.
    approval = gate.admitted()
    from experiments import mqr_jepa_temporal_world as parent
    folder = OUT / args.backend
    if args.phase == "freeze":
        check(not args.selection and not args.verify and not args.resume, "Invalid freeze")
        parent.panel.make_lock(folder, setup(args.backend, approval),
                               "Original uncompressed marker and all controls, admitted from development")
        print(sha(folder / "design.json"), flush=True)
        return folder, None, None
    record = parent.panel.selection(folder, args.selection)
    check(record["runtime"] == parent.panel.environment() and record["code"] == parent.panel.sources()
          and record["design"] == setup(args.backend, approval), "Changed public run")
    return folder, CACHE / "public" / args.backend, record["design"]


def inputs(direct: dict) -> dict:
    """Strip scores, solver outputs, reference trajectories and future observations before evaluation."""
    keys = ("task", "train_seed", "eval_seed", "n_eval", "starts", "environment_seeds")
    return dict(**{k: direct[k] for k in keys}, evaluation_config={"world": direct["evaluation_config"]["world"]},
                trace={"initial_history_sha256": direct["trace"]["initial_history_sha256"]})


def gather(row: dict, frames: list) -> tuple:
    """Only the controller input snapshots and nominal solver path may enter alternatives."""
    from experiments import mqr_jepa_marker_live as live
    from experiments import mqr_jepa_marker_response as policy
    check(len(row["updates"]) == len(frames) in (1, 2), "Different solve count")
    for log, (slots, history, x, g) in zip(row["updates"], frames, strict=True):
        check(slots == log["slots"] and log["history"] == digest(history)
              and log["images"] == dict(pixels=digest(x), goal=digest(g)), "Changed observation")
    if len(frames) == 1:
        return None, None
    slots, _, y, goal = frames[1]
    order, history, x, target = frames[0]
    check(order == list(range(100)) and slots == sorted(set(slots)) and slots
          and digest(target[slots]) == digest(goal), "Incomplete or changed slot")
    def pair(field):
        first, second = (live.source.unpack_array(entry[field]) for entry in row["updates"])
        return np.stack((first[slots], second), 1)
    z = pair("seen")
    return (policy.inputs.Inputs(z[:, :, 0], z[:, :, 1], z[:, :, 2:], pair("nominal"),
                                 np.stack((x[slots], goal, y), 1)), history[slots, -1])


def world(evaluator, model, base: dict, scale: np.ndarray, workers: int, nvidia: bool, archive) -> tuple:
    from experiments import mqr_jepa_marker_live as live
    from experiments import mqr_jepa_marker_response as policy
    frames = []

    class Snapshot(live.MarkerRuntime):
        def plan(self, slots, path, history, pixels, goal):
            value = super().plan(slots, path, history, pixels, goal)
            frames.append((list(slots), history.copy(), pixels.copy(), goal.copy()))
            return value

    with patch.object(live, "MarkerRuntime", Snapshot):
        row, timing = live.evaluate(evaluator, model, inputs(base), scale, workers, nvidia, archive)
    v, previous = gather({"updates": row["trace"]["updates"]}, frames)
    if v is None:
        return row, timing, {}
    choices = policy.propose(v, previous, scale, "cuda:0")
    record = live.read_adjustment(row["trace"]["updates"][1]["update"], len(previous), scale.shape[1])
    for k, x in record._asdict().items():
        check(digest(x.numpy()) == digest(choices[k][:, 0]), "Alternate replay changed primary "+k)
    return row, timing, choices


def aligned(row: dict, base: dict, identity: dict, choices: dict) -> tuple:
    from experiments import mqr_jepa_marker_live as live
    live.validate(row, base, identity, "ring")
    end = np.asarray(base["trace"]["live_steps"])
    slots = np.flatnonzero(end > 25)
    actual, previous = executed(row), executed(base)
    for i, n in enumerate(end):
        stop = min(25, n)
        check(digest(actual[:stop, i]) == digest(previous[:stop, i]), "Different first physical FIFO")
    if not len(slots):
        check(not choices, "Spurious second plan")
        return slots, None
    scale = np.asarray(row["scale"])
    u = np.concatenate((choices["nominal"][:, None], choices["command"]), 1)
    check(u.dtype == np.float32 and u.shape == (len(slots), len(NAMES), 25, scale.shape[1])
          and np.isfinite(u).all(), "Different plan dimensions")
    for j, i in enumerate(slots):
        for arm, trace, data in ((0, base["trace"], previous), (1, row["trace"], actual)):
            n = trace["live_steps"][i] - 25
            check(digest(data[25:25+n, i]) == digest(u[j, arm, :n]), "Different second FIFO")
    return slots, u


def mapping(queues: np.ndarray) -> list[int]:
    """Earlier equivalent arm in this slot. Compare all bytes, including the sign of zero."""
    check(queues.shape in ((len(NAMES), 25, 2), (len(NAMES), 25, 5))
          and queues.dtype == np.float32 and np.isfinite(queues).all(), "Invalid commands")
    seen = {}
    return [seen.setdefault(q.tobytes(), j) for j, q in enumerate(queues)]


def replay(env, archive, row: dict, slots: np.ndarray, plans: np.ndarray | None) -> dict:
    from experiments import mqr_jepa_temporal_prefix as native
    task = row["task"]
    prefix = executed(row)
    records = {}
    for j, slot in enumerate(slots.tolist()):
        source = native.initial(task, archive, row["starts"][slot])
        owner = mapping(plans[j])
        states = {}
        for k, representative in enumerate(owner):
            if k < 2 or representative != k:
                continue
            command = np.concatenate((prefix[:25, slot], plans[j, k]), 0)
            hit, path = native.execute(env, task, source, row["eval_seed"], slot, command)
            states[NAMES[k]] = dict(hit=hit, path=path.tolist(), sent=digest(command[:len(path)]))
        records[str(slot)] = dict(owner=owner, states=states)
    return records


def compare(a: dict, b: dict, task: str) -> float:
    from experiments import mqr_jepa_temporal_replan as fork
    check(a.keys() == b.keys(), "Changing membership")
    peak = 0.
    for slot, group in a.items():
        other = b[slot]
        check(group["owner"] == other["owner"] and group["states"].keys() == other["states"].keys(),
              "Changed reuse mapping")
        for k, record in group["states"].items():
            again = other["states"][k]
            x, y = np.asarray(record["path"]), np.asarray(again["path"])
            check(record["hit"] == again["hit"] and record["sent"] == again["sent"] and
                  fork.same_path(x, y, task), "Changed physical replay")
            peak = max(peak, float(np.max(np.abs(x-y))))
    return peak

def completed(folder: Path, cache: Path, task: str, key: str, signature: str) -> tuple:
    from experiments import mqr_jepa_marker_response as policy
    from experiments import mqr_jepa_temporal_world as prior
    first, second = (prior.record(folder, signature, "world", i, task, key) for i in (1, 2))
    check(prior.kernel.matched(first["row"], second["row"]) == second["comparison"]
          and first["outputs"] == second["outputs"], "Changing World submissions")
    data = policy.fit.retrieve(cache / (key+".npz"), first["outputs"])
    return first["row"], data


def candidate(folder: Path, cache: Path, args: argparse.Namespace, spec: dict, evaluator, model,
              archive, w: int, draw: int) -> tuple[str, str]:
    from experiments import mqr_jepa_marker_live as live
    from experiments import mqr_jepa_marker_response as policy

    parent, task, signature = live.source, args.task, args.selection
    step = 2 if args.verify else 1
    key = parent.kernel.name(task, w, draw)
    path = parent.cell_path(folder, args.phase, step, key)
    meta = dict(selection=signature, key=key, attempt=step)
    base, identity, scale = parent.references(spec, task, w, draw, archive, bool(args.pilot))[:3]
    if args.pilot:
        check(base["split"] == "dev", "Only old development inputs for pilots")
    old = parent.record(folder, signature, args.phase, 1, task, key) if step == 2 else None
    if path.exists():
        check(args.resume and not args.pilot, "Cannot replace existing output")
        saved = read(path)
        check(all(saved[k] == v for k, v in meta.items()), "Changed resumed cell")
        if args.phase == "world":
            data = policy.fit.retrieve(cache / (key+".npz"), saved["outputs"])
            aligned(saved["row"], base, identity, data)
            if old is not None:
                check(old["outputs"] == saved["outputs"]
                      and parent.kernel.matched(old["row"], saved["row"]) == saved["comparison"],
                      "Different resumed result")
        elif old is not None:
            check(compare(old["branches"], saved["branches"], task) == saved["peak"], "Changed path")
    elif args.phase == "world":
        row, timing, data = world(evaluator, model, base, scale, spec["workers"][task],
                                  args.backend == "nvidia", archive)
        aligned(row, base, identity, data)
        outputs = policy.fit.retain(cache / (key+".npz"), data, args.verify)
        if old is not None:
            check(outputs == old["outputs"], "Proposal repeat changed")
            meta["comparison"] = parent.kernel.matched(old["row"], row)
        parent.clips.save(path, dict(**meta, row=row, timing=timing, outputs=outputs), False)
    else:
        row, data = completed(folder, cache, task, key, signature)
        slots, queues = aligned(row, base, identity, data)
        with parent.prior.simulator(task) as env, (policy.sim.paired(env) if task == "cube" else nullcontext()):
            result = replay(env, parent.fork.view(task, archive, row["starts"]), row, slots, queues)
        if old is not None:
            meta["peak"] = compare(old["branches"], result, task)
        parent.clips.save(path, dict(**meta, branches=result), False)
    print("Checked marker", args.phase, step, key, flush=True)
    return key, sha(path)


def run(args: argparse.Namespace) -> None:
    folder, cache, spec = prepare(args)
    if args.phase == "freeze":
        return
    from experiments import mqr_jepa_temporal_world as parent
    import h5py
    import hdf5plugin  # noqa: F401
    check(args.task in spec["tasks"] and not (args.pilot and args.resume), "Unexpected task")
    evaluator = None
    context = nullcontext()
    if args.phase == "world":
        parent.e1.bind_gpu()
        import cv2
        import eval as evaluator
        from sdpa_policy import sdpa_kernel_context
        cv2.setNumThreads(1)
        context = sdpa_kernel_context("math")
    cells = {}
    with h5py.File(parent.clips.HOME / "datasets" / (TASKS[args.task]+".h5"), "r", swmr=True) as archive, context:
        for w in spec["weights"]:
            scope = parent.kernel.load_model(evaluator, args.task, w) if evaluator else nullcontext()
            with scope as model:
                for draw in spec["draws"]:
                    k, stamp = candidate(folder, cache, args, spec, evaluator, model, archive, w, draw)
                    cells[k] = stamp
    step = 2 if args.verify else 1
    check(spec == prepare(args)[2], "Changed inputs")
    dest = folder / f"{args.phase}{step}-{args.task}.json"
    parent.clips.save(dest, dict(selection=args.selection, cells=cells, phase=args.phase, attempt=step), False)
    print("Verified marker", args.phase, step, args.task, len(cells), flush=True)


def options(audit: bool = False) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    if audit:
        p.set_defaults(phase="audit", resume=False)
    else:
        p.add_argument("phase", choices=("freeze", "world", "branch"))
        p.add_argument("--resume", action="store_true")
    p.add_argument("--task", choices=(*TASKS, "all"), default="all")
    p.add_argument("--backend", choices=("mesa", "nvidia"), default="mesa")
    p.add_argument("--selection", default="")
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run(options())
