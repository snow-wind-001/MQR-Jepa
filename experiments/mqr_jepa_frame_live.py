"""Run one uninterrupted native trajectory per visual origin, using only selected-branch feedback."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_frame_growth as trial
from mqr.jepa import frame_controller as live

run, sim, sha = trial.run, trial.sim, trial.sha
native, src, finish = sim.native, run.src, run.finish


def parent(args) -> argparse.Namespace:
    return argparse.Namespace(task=args.task, pilot=int(bool(args.pilot)), nvidia=False)


def root(args) -> Path:
    folder = trial.roots(parent(args))[0]
    return folder/(f"live{args.pilot}" if args.pilot else "live")


class ObservedSlot:
    """Count simulator boundary calls independently of execution-stage reports."""

    def __init__(self, env):
        self.env_instance = env
        self.started = self.done = False
        self.commands = []

    def __getattr__(self, name):
        return getattr(self.env_instance, name)

    def reset(self, *, seed):
        check(not self.started, "Attempted to restore an already running slot")
        self.started = True
        return self.env_instance.reset(seed=seed)

    def step(self, command):
        check(self.started and not self.done and len(self.commands) < 50, "Extraneous live command")
        self.commands.append(command.copy())
        response = self.env_instance.step(command)
        self.done = bool(response[2])
        return response

    def receipt(self) -> dict:
        check(self.started and self.commands and (self.done or len(self.commands) == 50),
              "Unfinished physical trajectory")
        return dict(resets=1, steps=len(self.commands), hit=self.done, issued=digest(np.stack(self.commands)))


@contextmanager
def read_guard(args):
    """Restrict Python open events in both secant trees while the controller is running."""
    cfg = parent(args)
    base = src.roots(args.task, cfg.pilot)[0]
    folder, weights = run.roots(cfg)
    allowed = {p.resolve() for p in (base/"design.json", folder/"design.json", folder/"fit.json")}
    areas = tuple(p.resolve() for p in (src.CACHE, src.OUT))
    files_read = set()
    guarding = True

    def observe(event, items):
        if not guarding or event != "open" or isinstance(items[0], int):
            return
        path = Path(os.fsdecode(items[0])).resolve()
        if any(path.is_relative_to(area) for area in areas):
            check(path in allowed, "Unexpected secant file during decisions: "+str(path))
            files_read.add(str(path.relative_to(ROOT)))

    sys.addaudithook(observe)
    try:
        report = read(folder/"fit.json")
        for seed in run.SEEDS:
            step = report["models"]["ring"][str(seed)]["selected"]
            check(str(step) in {str(x) for x in ((1, 2) if cfg.pilot else run.STEPS)}, "Unexpected readout epoch")
            path = (weights/"ring"/str(seed)/(str(step)+".npz")).resolve()
            check(path.parent == (weights/"ring"/str(seed)).resolve(), "Invalid readout path")
            allowed.add(path)
        if not cfg.pilot:
            allowed.add((folder/"fit.verified.json").resolve())
        yield files_read
        check(files_read == {str(p.relative_to(ROOT)) for p in allowed}, "Missing registered input")
    finally:
        guarding = False


def files(args) -> dict:
    """No counterfactual trajectories, command records or audit results in the input set."""
    config = parent(args)
    inputs = src.roots(args.task, config.pilot)[0]
    training, _ = run.roots(config)
    paths = [Path(p.__file__) for p in (trial, run, sim, src, src.prior, native, run.plan, run.plan.sensor,
                                        finish, live, live.frame, live.value, run.fit, sim.cube)]
    paths += [Path(__file__), ROOT/"analysis/mqr_jepa_frame_live_protocol.md",
              ROOT/"analysis/mqr_jepa_frame_live.py", ROOT/"test_mqr_jepa_frame_live.py",
              inputs/"design.json", training/"design.json", training/"fit.json", src.HOME/"meta/e1_MANIFEST.json"]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def setup(args, gpu: str) -> tuple:
    """Read only the development design and independently fitted readout metadata."""
    cfg = parent(args)
    base = src.roots(args.task, cfg.pilot)[0]
    folder, weights = run.roots(cfg)
    design = read(base/"design.json")
    desc, report = read(folder/"design.json"), read(folder/"fit.json")
    check(not args.nvidia and os.environ.get("MUJOCO_EGL_DEVICE_ID") == "4"
          and report["design"] == sha(folder/"design.json") and desc["gpu"] == gpu
          and design["task"] == desc["task"] == args.task and design["pilot"] == desc["pilot"] == cfg.pilot
          and desc["parents"]["inputs"] == sha(base/"design.json")
          and desc["weights"] == design["weights"] and desc["scales"] == design["scale"],
          "Unmatched training configuration")
    if not cfg.pilot:
        check(read(folder/"fit.verified.json") == dict(record=sha(folder/"fit.json")), "Unverified actor fit")
    scale = np.asarray(design["scale"])
    models = trial.actors(report, weights, scale.shape[1])
    return design, scale, models, report["fallback"], sha(folder/"fit.json")


def maps(data: dict) -> dict:
    return {k: digest(v) for k, v in data.items()}


def matrices(controller: live.FrameController) -> dict:
    return {name.replace(".", "-"): digest(t.cpu().numpy())
            for name, t in controller.state_dict()["matrices"].items()}


def direct(net, processor, rgb: np.ndarray, goal: np.ndarray, history: np.ndarray) -> tuple:
    """The upstream nominal solution is the only predictor call for this stage."""
    info = src.prior.input_batch(processor, rgb, goal, history)
    base, log, *_ = src.prior.observed(net, info, False)
    seen = base["seen"]
    plan = live.DirectPlan(seen[:, 0], seen[:, 1], seen[:, 2:], base["nominal"], history)
    return plan, dict(log=log, pixels=digest(rgb), target=digest(goal), fields=maps(vars(plan)))


def execute(envs: list, task: str, ids: np.ndarray, commands: np.ndarray, offset: int) -> dict:
    """Execute exactly one 25-step stage. No reset or restoration is permitted here."""
    check(offset in (0, 25) and ids.dtype == np.int64 and ids.ndim == 1
          and np.all((ids >= 0) & (ids < len(envs))) and np.all(np.diff(ids) > 0)
          and commands.dtype == np.float32 and commands.shape == (len(ids), 25, 5 if task == "cube" else 2)
          and np.isfinite(commands).all(), "Malformed live plan")
    if not len(ids):
        return {}
    sample = sim.HORIZONS if not offset else finish.FRAMES
    rows = []
    for i, plan in zip(ids, commands, strict=True):
        env = envs[i]
        row = dict(frames=np.zeros((len(sample), 224, 224, 3), np.uint8))
        for t, u in enumerate(plan):
            hit, step = finish.execute_step(env, task, u)
            if not t:
                for field, v in step.items():
                    dtype = dict(sent=np.float32, clipped=bool, inner=np.int8).get(field, np.float64)
                    row[field] = np.zeros((25, *np.shape(v)), dtype=dtype)
            for field, v in step.items():
                row[field][t] = v
            stop = offset+t+1
            if stop in sample:
                row["frames"][sample.index(stop)] = sim.color(env)
            if hit:
                break
        row.update(success=np.bool_(hit), stop=np.int16(stop))
        rows.append(row)
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def resets(envs: list, task: str, archive, origins: list, start: int) -> dict:
    restored, first = [], []
    for j, (env, origin) in enumerate(zip(envs, origins, strict=True)):
        i = start+j
        native.reset(env, task, native.initial(task, archive, origin), src.SEED+i-i%100, i%100)
        restored.append(sim.snapshot(env, task))
        first.append(sim.color(env))
    return maps(dict(restored=np.stack(restored), origin=np.stack(first)))


def batch(controller: live.FrameController, envs: list, task: str, net, processor,
          archive, origins: list, start: int, width: int) -> dict:
    """Only the simulator owns the physical state. Planning sees two sets of RGB inputs."""
    n, b = len(origins), controller.batch
    check(len(envs) == n and n and len({id(e) for e in envs}) == n, "Independent environments required")
    before = controller.state_dict()["rule"]
    out = dict(state=matrices(controller), rule=before, batch=b,
               restored=resets(envs, task, archive, origins, start))
    rgb, goal, history = src.visible(archive, origins, width)
    nominal, out["start"] = direct(net, processor, rgb, goal, history)
    first = controller.issue(b, nominal)
    out["prefix"] = digest(first.commands)
    out["first"] = maps(dict(support=run.array(first.prediction.support),
                             estimate=run.array(first.prediction.innovation)))
    prior = execute(envs, task, np.arange(n, dtype=np.int64), first.commands, 0)
    out["physical"] = maps(prior)
    slots = np.flatnonzero(~prior["success"]).astype(np.int64)
    out["slots"] = slots.tolist()
    proposal, out["again"] = None, None
    if len(slots):
        check((prior["stop"][slots] == 25).all(), "Missing a full observed prefix")
        color, _ = run.plan.sensor.local_frame(rgb[slots], prior["frames"][slots, -1])
        proposal, out["again"] = direct(net, processor, color, goal[slots], prior["sent"][slots, -5:])
    decision = controller.replan(b, slots, proposal, receipt=first.receipt)
    out["second"] = maps({k: run.array(v) for k, v in decision.plans._asdict().items()})
    out["commands"] = digest(decision.commands)
    result = execute(envs, task, slots, decision.commands, 25)
    outcome = result["success"] if len(slots) else np.empty(0, bool)
    out["continuation"] = maps(result)
    out["label"] = digest(outcome)
    out["event"] = controller.feedback(b, slots, outcome, receipt=decision.receipt)
    out["next"] = matrices(controller)
    out["rule_after"] = controller.state_dict()["rule"]
    check(controller.storage["pending"] == 0 and controller.batch == b+1, "Incomplete feedback")
    return out


def submit(args) -> None:
    gpu = trial.fit.bind()
    import cv2
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    cv2.setNumThreads(1)
    with read_guard(args) as inputs:
        config, streams = collect(args, gpu, evaluator, h5py, sdpa_kernel_context)
    sim.write(root(args)/"native.json", dict(gpu=gpu, files=config, streams=streams,
                                              opened=sorted(inputs)), args.verify)
    print("Verified uninterrupted streams", args.task, len(streams), flush=True)


def collect(args, gpu: str, evaluator, h5py, sdpa_kernel_context) -> tuple:
    config = files(args)
    design, scale, models, fallback, token = setup(args, gpu)
    pre = src.prior.processor(evaluator, scale)
    batches = list(run.split_batches(args.pilot, "diagnostic"))
    streams = {}
    with ExitStack() as handles:
        handles.enter_context(sdpa_kernel_context("math"))
        envs = [handles.enter_context(native.simulator(args.task)) for _ in range(src.BATCH)]
        if args.task == "cube":
            handles.enter_context(sim.paired(envs[0]))
        archive = handles.enter_context(h5py.File(src.HOME/"datasets"/(src.TASKS[args.task]+".h5"),
                                                 "r", swmr=True, rdcc_nbytes=64*2**20))
        for w in TRAIN:
            keys = [(k, s) for k, j, s, _ in batches if j == w]
            if not keys:
                continue
            weight = sha(src.HOME/"checkpoints"/src.e1.checkpoint(src.HOME, args.task, w))
            identity = f"{weight}/local/{token}"
            control = live.FrameController(models, scale, identity, fallback=fallback)
            logs = {}
            with src.network(args.task, w) as net:
                for k, s in keys:
                    check(design["weights"][k] == w, "Incorrect stream for this origin")
                    slots = [ObservedSlot(e) for e in envs]
                    logs[k] = batch(control, slots, args.task, net, pre, archive,
                                    design["origins"][s], s.start, scale.shape[1])
                    logs[k]["boundary"] = [slot.receipt() for slot in slots]
                    print("Submitted native controller", args.task, w, k, flush=True)
            streams[str(w)] = dict(identity=identity, batches=logs)
    check(config == files(args) and sum(len(s["batches"]) for s in streams.values())
          == (1 if args.pilot else 48), "Incomplete or changed live stream")
    return config, streams


if __name__ == "__main__":
    submit(run.direction.options(__doc__))
