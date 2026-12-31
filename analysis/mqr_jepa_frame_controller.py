"""Replay the online controller from nominal inputs and restart after every selected outcome batch."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_frame_growth as audit
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from mqr.jepa import frame_controller as live

trial, run, sha = audit.trial, audit.run, audit.sha
src, plans = run.src, run.plan


def signatures(state: dict) -> dict:
    return {k.replace(".", "-"): digest(v.cpu().numpy()) for k, v in state["matrices"].items()}


def check_requests(commands: np.ndarray, sent: np.ndarray, steps: np.ndarray) -> int:
    """The final successful command is included. Never count post-stop padding."""
    check(commands.shape == sent.shape and sent.ndim == 3 and sent.shape[1] == 25
          and steps.shape == (len(sent),) and np.issubdtype(steps.dtype, np.integer)
          and ((1 <= steps) & (steps <= 25)).all(), "Different live command sequence")
    active = np.arange(25) < steps[:, None]
    check(digest(commands[active]) == digest(sent[active]) and not sent[~active].any(),
          "Different command up to first hit or nonempty padding")
    return int(steps.sum())


def eligible(hits: np.ndarray, steps: np.ndarray) -> np.ndarray:
    check(hits.ndim == 1 and hits.dtype == np.bool_ and steps.shape == hits.shape
          and np.issubdtype(steps.dtype, np.integer) and ((1 <= steps) & (steps <= 25)).all()
          and np.all(hits | (steps == 25)), "Missing or invalid prefix")
    return np.flatnonzero(~hits).astype(np.int64)


def active_outcomes(post: dict, slots: np.ndarray, action: np.ndarray, commands: np.ndarray) -> tuple:
    """Only the replay harness can see the other branches."""
    check(action.shape == slots.shape and np.issubdtype(action.dtype, np.integer)
          and np.all((action >= 0) & (action < 5)), "Unknown selected action")
    on = np.zeros(len(post["active"]), bool)
    on[slots] = True
    check(np.all(post["active"][:, 5:] == on[:, None]) and not post["sent"][~on, 5:].any(),
          "Incorrect active set or commands after termination")
    ix = slots, 5+action
    outcome = post["success"][ix]
    stop = post["stop"][ix]
    check((outcome | (stop == 50)).all(), "Early stop without success")
    return outcome, check_requests(commands, post["sent"][ix], stop-25)


def replay(controller: live.FrameController, key: str, log: dict, env: tuple, data, selection: slice,
           archive, processor) -> dict:
    """Open measured t25 observations only after the first issue. Score after the second issue."""
    before = controller.state_dict()
    check(log["state"] == signatures(before) and log["rule"] == before["rule"]
          and log["bytes"] == controller.storage["statistics"], "Different previous stream state")
    step = controller.batch
    physical, records = env
    inputs = data.first["batches"][key]
    x = src.load(data.inputs, key, inputs)
    start, goal, history = src.visible(archive, data.cfg["origins"][selection], x["history"].shape[2])
    check(digest(start) == inputs["log"]["pixels"] and digest(goal) == inputs["log"]["target"]
          and digest(history) == digest(x["history"]), "A different origin, goal or action history")
    first = live.DirectPlan(x["start"], x["goal"], x["paths"][:, 0], x["requests"][:, 0], history)
    prefix = controller.issue(step, first)
    early = controller.storage
    check(log["first"] == dict(estimate=digest(run.array(prefix.prediction.innovation)),
                               support=digest(run.array(prefix.prediction.support))),
          "Forecast or ordering changed")
    check(digest(prefix.commands) == digest(x["commands"][:, 0]), "Not a Direct prefix")
    seen = plans.get(physical/(key+".npz"), records["batches"][key]["arrays"],
                     ("sent", "success", "stop", "frames"))
    stop = seen["stop"][:, 0]
    slots = eligible(seen["success"][:, 0], stop)
    issued = check_requests(prefix.commands, seen["sent"][:, 0], stop)
    p = data.last["batches"][key]
    second = p["logs"][5]
    check(second["slots"] == slots.tolist(), "Unobserved active set")
    y = plans.get(data.proposals/(key+".npz"), p["arrays"], ("start", "target", "paths", "requests"))
    proposal = None
    if len(slots):
        image = plans.sensor.local_frame(start[slots], seen["frames"][slots, 0, -1])[0]
        prior = seen["sent"][slots, 0, -5:]
        info = src.prior.input_batch(processor, image, goal[slots], prior)
        check(digest(prior) == second["history"] and digest(image) == second["observed"]
              and {k: src.e1.array_digest(v) for k, v in info.items()} == second["inputs"],
              "Unmatched achieved image, goal or actual command history")
        proposal = live.DirectPlan(y["start"][slots, 5], y["target"][slots, 5], y["paths"][slots, 5],
                                   y["requests"][slots, 5], prior)
    decision = controller.replan(step, slots, proposal, receipt=prefix.receipt)
    late = controller.storage
    action = run.array(decision.plans.action)
    check(all(digest(run.array(v)) == log["second"][field] for field, v in decision.plans._asdict().items()),
          "Different proposals, scores, or actions")
    if proposal is not None:
        check(digest(live.alternatives(proposal.blocks)) == digest(y["requests"][slots, 5:]),
              "Unexpected normalized candidate set")
    commands = plans.get(data.proposals/(key+".npz"), p["arrays"], ("commands",))["commands"]
    check(digest(decision.commands) == digest(commands[slots, 5+action]), "Different selected command queue")
    facts = plans.get(data.cache/(key+".npz"), data.physical["batches"][key]["arrays"],
                      ("sent", "success", "stop", "active"))
    outcome, continued = active_outcomes(facts, slots, action, decision.commands)
    check(digest(outcome) == log["label"], "Wrong selected feedback")
    event = controller.feedback(step, slots, outcome, receipt=decision.receipt)
    after = controller.state_dict()
    check(event == log["event"] and signatures(after) == log["next"] and controller.storage["pending"] == 0,
          "Different update, admission, or leaked episode")
    return dict(batch=step, starts=len(start), live=len(slots), first=issued, second=continued,
                exact_25=int((seen["success"][:, 0] & (stop == 25)).sum()),
                commands=digest(decision.commands), before=before["checksum"], after=after["checksum"],
                issued=early, replanned=late, chosen=digest(action))


def verify(args) -> None:
    gpu = run.fit.bind()
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401

    folder, _, record = audit.binding(args)
    check(read(folder/"design.json")["gpu"] == gpu and
          read(folder/"audit.json")["submitted"] == sha(folder/"submitted.json"), "Unbound parent study")
    if not args.pilot:
        check(read(folder/"audit.verified.json") == dict(record=sha(folder/"audit.json")),
              "Full controller checks require two prior audits")
    files = [Path(__file__), Path(live.__file__), Path(trial.__file__), Path(audit.__file__),
             ROOT/"analysis/mqr_jepa_frame_controller_protocol.md", ROOT/"test_mqr_jepa_frame_controller.py",
             ROOT/"test_mqr_jepa_frame_controller_audit.py", folder/"submitted.json", folder/"audit.json"]
    def design():
        return {str(p.relative_to(ROOT)): sha(p) for p in files}
    spec = design()
    _, fitted, report, _, data = trial.parents(args)
    cfg, _, _, _, cache, physical = plans.context(args)
    check(data.cfg == cfg, "Missing native prefix")
    scale = np.asarray(cfg["scale"])
    models = trial.actors(report, fitted, scale.shape[1])
    processor = src.prior.processor(evaluator, scale)
    sources = {k: sl for k, _, sl in src.batches(bool(args.pilot))}
    timeline = {}
    with h5py.File(src.HOME/"datasets"/(src.TASKS[args.task]+".h5"), "r", swmr=True) as archive:
        for w in TRAIN:
            keys = trial.paths(data, args.pilot, w)
            if not keys:
                continue
            check(len(keys) == (1 if args.pilot else 16)
                  and keys == sorted(record["logs"][str(w)]), "Incomplete stream")
            weight = sha(src.HOME/"checkpoints"/src.e1.checkpoint(src.HOME, args.task, w))
            source = weight + "/" + data.refs["plans"]
            def build():
                return live.FrameController(models, scale, source, fallback=report["fallback"])
            controller = build()
            timeline[str(w)] = {}
            for key in keys:
                log = record["logs"][str(w)][key]["grow"]
                row = replay(controller, key, log, (cache, physical), data, sources[key], archive, processor)
                saved = controller.state_dict()
                controller = build()
                controller.load_state_dict(saved)
                check(saved["checksum"] == controller.state_dict()["checksum"]
                      and asdict(controller._bank.rule) == saved["rule"], "Incorrect restart")
                timeline[str(w)][key] = row
                print("Rebuilt online frame controller", args.task, w, key, flush=True)
    check(len(timeline) == (1 if args.pilot else 3) and spec == design(), "Partial or changed replay")
    output = folder/("controller"+str(args.pilot) if args.pilot else "controller")/"replay.json"
    trial.sim.write(output, dict(provenance=spec, gpu=gpu, streams=timeline), args.verify)
    print("Verified online controller", args.task, len(timeline), flush=True)


if __name__ == "__main__":
    verify(run.direction.options(__doc__))
