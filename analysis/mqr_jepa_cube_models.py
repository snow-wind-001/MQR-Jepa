"""Link complete native Cube replays to independent E1/E5 actor checks with aligned history."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", choices=("temporal_world", "e5_study"), required=True)
    p.add_argument("--verify", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = options()
    if args.study == "e5_study":
        # E5 must win its isolated import path before importing E1 tooling.
        from experiments import mqr_jepa_e5_runtime
        uuid = mqr_jepa_e5_runtime.device()
        runtime = mqr_jepa_e5_runtime.start()

from analysis import mqr_jepa_cube_groups as groups
from analysis.mqr_jepa_intact_audit import check, digest, read

replay, sha = groups.checker.replay, groups.sha


def tail(previous: torch.Tensor, planned: list[torch.Tensor], paper: bool) -> torch.Tensor:
    """Match the release's offset j*D and batch stride (j+1)*D, even when B=1."""
    if not planned:
        return previous
    # E1 has replaced its last context action before appending. E5 retains
    # the initial action and appends. Only the newest entry goes to the actor.
    blocks = [previous[:, 0], *planned] if paper else [*planned, planned[-1]]
    return torch.stack(blocks, 1)[:, -1:]


@torch.inference_mode()
def aligned(model, info: dict, paper: bool = False) -> tuple:
    device = next(model.parameters()).device
    def image(key):
        x = info[key].to(device)[:, 0]
        return model.projector(model.encoder(x, interpolate_pos_encoding=True).last_hidden_state[:, 0])

    previous = info["action"].to(device)
    states, target, outputs = [image("pixels")], image("goal"), []
    check(model.predictor.pos_embedding.size(1) == 3 and previous.shape[1:] == (1, 25),
          "Unexpected Cube policy layout")
    for i in range(5):
        last = model.action_encoder(tail(previous, outputs, paper))[:, -1]
        z = states[-1]
        if paper:
            action, _ = model.inverse_actor(z, target, last)
        else:
            action = model.intent_actor.action_mean(z, model.goal_intent(z, target, 5-i), last)
        outputs.append(action)
        if paper:
            from analysis import mqr_jepa_e5_study as study
            advance = study.predict(model, states, [previous[:, 0], *outputs])
        else:
            code = model.action_encoder(torch.stack(outputs[-3:], 1))
            advance = model.predict(torch.stack(states[-3:], 1), code)[:, -1]
        states.append(advance)
    return (torch.stack([states[0], target, *states[1:]], 1).cpu().numpy(),
            torch.stack(outputs, 1).cpu().numpy())


def backed(path: Path) -> dict:
    check(read(path.with_suffix(".verified.json")) == dict(record=sha(path)), "Unsigned Cube record")
    return read(path)


def run(study: str, verify: bool) -> None:
    home = groups.OUT/study
    root, _ = groups.folders(study)
    config = groups.design(study)
    result = root/"audit-cube.json"
    native = home/"physics.json"
    book = backed(native)
    check(book["design"] == sha(home/"design.json") and read(home/"design.json") == config,
          "Unbound Cube report")
    jobs = groups.jobs(study)
    check(len(jobs) == len(book["rows"]), "Wrong number of independent replays")
    for job in jobs:
        _, w, d, _, _, label = job
        key = groups.run.kernel.name("cube", w, d)+"/"+label
        for phase in ("first", "second"):
            check(read(home/phase/(key+".json")) == dict(job=list(job), design=book["design"], row=book["rows"][key]),
                  "Raw Cube group missing")
    index = groups.Receipts(book["rows"])
    calls = []
    paper = study == "e5_study"
    if paper:
        from analysis import mqr_jepa_e5_study as module
    else:
        module = replay
    function = "forward" if paper else "actor"
    old = getattr(module, function)

    def check_layout(model, info):
        before = old(model, info)
        now = aligned(model, info, paper)
        difference = [float(np.max(abs(x-y))) for x, y in zip(before, now, strict=True)]
        calls.append(dict(n=len(now[0]), delta=difference, z=digest(now[0]), u=digest(now[1])))
        return now

    cfg = argparse.Namespace(task="cube", backend="mesa", pilot=0, verify=verify,
                             selection=groups.SELECTION[study])
    lock = dict(selection=cfg.selection, physics=sha(native), model=sha(Path(__file__)),
                tests=sha(ROOT/"test_mqr_jepa_cube_groups.py"), reset=book["design"])
    groups.clips.save(home/"model_design.json", lock, verify)
    # All trajectory calls are bound to two actual, independently stepped CPU
    # replays. The original ordering, derivative checks and outcome code run unchanged.
    with patch.object(replay, "physical", index.physical), patch.object(module, function, check_layout):
        if paper:
            module.validate(cfg, runtime, uuid)
        else:
            groups.checker.validate_task(cfg)
    check(not index.rows and calls and groups.design(study) == config
          and read(native) == book and read(result)["selection"] == cfg.selection,
          "Missing or changed trajectory/model match")
    if verify:
        backed(result)
    data = dict(design=sha(home/"model_design.json"), audit=sha(result), groups=len(book["rows"]),
                resets=sum(v["trace"]["resets"] for v in book["rows"].values()), calls=calls)
    groups.clips.save(home/"confirmed.json", data, verify)
    if verify:
        groups.clips.save(home/"confirmed.verified.json", dict(record=sha(home/"confirmed.json")), False)
    print("Verified paired Cube model and physics", study, len(calls), data["groups"], data["resets"], flush=True)


if __name__ == "__main__":
    run(args.study, args.verify)
