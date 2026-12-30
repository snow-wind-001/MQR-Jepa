"""Commit projected JEPA plans on existing development inputs before inspecting effects."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_temporal_prefix as prior
from mqr.jepa import waypoint as rule

sha, clips = prior.sha, prior.clips
OUT, CACHE = prior.OUT / "waypoint", prior.CACHE / "waypoint"


def paths(pilot: bool) -> tuple[Path, Path]:
    return (CACHE / "pilot", CACHE / "pilot") if pilot else (OUT, CACHE / "native")


def inputs(task: str) -> tuple[Path, Path]:
    if task == "cube":
        return prior.PREFIX / "paired" / "cube", prior.root("cube", False)[1]
    return prior.root("planar", False)


def grid(pilot: bool) -> list[tuple]:
    return prior.cells("planar", pilot)+([] if pilot else prior.cells("cube", False))


def design(gpu: str, pilot: bool) -> dict:
    files = [Path(__file__), Path(rule.__file__), ROOT / "analysis/mqr_jepa_waypoint.py",
             ROOT / "analysis/mqr_jepa_waypoint_protocol.md", ROOT / "test_mqr_jepa_waypoint.py"]
    layouts = {}
    for scope in (["planar"] if pilot else ["planar", "cube"]):
        folder, _ = inputs(scope)
        layout = prior.design(gpu, scope, False)
        check(layout == read(folder / "design.json"), "Unexpected archived inputs")
        for tag in ("submitted", "outcomes"):
            record = folder / (tag+".json")
            check(read(record.with_suffix(".verified.json")) == {"record":sha(record)}, "Missing prior check")
            files.append(record)
        layouts[scope] = sha(folder / "design.json")
    return dict(code={str(p.relative_to(ROOT)):sha(p) for p in files}, layouts=layouts,
                pilot=pilot, cells=[list(c) for c in grid(pilot)], methods=list(rule.METRICS),
                gpu=gpu, threshold=.01, minimum_planar=10, primary="ring")


def infer(model, seen: np.ndarray, u: np.ndarray, device: str) -> dict:
    path, target, leaves = prior.graph(model, seen, u, device)
    pair = rule.differentiate(path, target, leaves)
    q = rule.temporal.events(path).detach()
    out = {k:v.detach().cpu().numpy() for k, v in pair._asdict().items()}
    for name in rule.METRICS:
        update = rule.protect(q, pair, name)
        for key, value in update._asdict().items():
            out[name+"_"+key] = value.cpu().numpy()
    return out


def save(path: Path, data: dict, verify: bool) -> None:
    clips.save(path, data, verify)
    if verify:
        clips.save(path.with_suffix(".verified.json"), dict(record=sha(path)), False)


def run(args) -> None:
    gpu = prior.e1.bind_gpu()
    import eval as evaluator
    from sdpa_policy import sdpa_kernel_context

    spec = design(gpu, args.pilot)
    folder, cache = paths(args.pilot)
    clips.save(folder / "design.json", spec, args.verify)
    book = dict(design=sha(folder / "design.json"), cells={})
    print("Locked waypoint", book["design"], flush=True)
    with sdpa_kernel_context("math"):
        for task, w in grid(args.pilot):
            base, _, seen, u = prior.starts(task, w)
            key = prior.kernel.name(task, w, base["eval_seed"])
            with prior.kernel.load_model(evaluator, task, w) as model:
                output = infer(model, seen, u, "cuda")
            del model
            torch.cuda.empty_cache()
            book["cells"][key] = {k:clips.array(cache / key / (k+".npy"), a, args.verify)
                                  for k, a in output.items()}
            print("Submitted waypoint", key, flush=True)
    check(spec == design(gpu, args.pilot), "Changed upstream")
    save(folder / "submitted.json", book, args.verify)
    print("Verified waypoint submissions", len(book["cells"]), flush=True)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(options())
