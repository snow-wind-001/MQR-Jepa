"""Complete the E1 prediction window from each surviving slot's own first plan."""
from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, check, read
from experiments import mqr_jepa_temporal_replan as earlier
from mqr.jepa import forecast_context as context

clips, prior, sha = earlier.clips, earlier.prior, earlier.sha
OUT, CACHE = prior.OUT / "context", prior.CACHE / "context"


def paths(scope: str, pilot: bool) -> tuple[Path, Path]:
    cache = CACHE / ("pilot2" if pilot else "native") / scope
    return (cache if pilot else OUT / scope), cache


def source(scope: str) -> tuple:
    """Read the already certified prefix. The physical command arrays have not changed."""
    folder = prior.PREFIX / "paired" if scope == "cube" else prior.PREFIX
    with patch.object(prior, "PREFIX", folder):
        return earlier.parent(scope, False)


def design(gpu: str, scope: str, pilot: bool) -> dict:
    files = [Path(__file__), Path(context.__file__), ROOT / "analysis/mqr_jepa_context.py",
             ROOT / "analysis/mqr_jepa_context_protocol.md", ROOT / "test_mqr_jepa_context.py",
             ROOT / "analysis/mqr_jepa_cube_replay.py", ROOT / "experiments/mqr_jepa_cube_reset.py"]
    if scope == "cube":
        confirmation = OUT.parents[2]/"cube_audit"/"confirmed"/"temporal_prefix.json"
        check(read(confirmation)["result"] == sha(prior.PREFIX / "paired/cube/outcomes.json"),
              "Missing paired Cube prefix")
        files.append(confirmation)
    folder = prior.PREFIX / "paired" if scope == "cube" else prior.PREFIX
    with patch.object(prior, "PREFIX", folder):
        baseline = earlier.design(gpu, scope, False)
    return dict(code={str(p.relative_to(ROOT)):sha(p) for p in files}, original=baseline, pilot=pilot,
                entries=[list(c) for c in earlier.grid(scope, pilot)], modes=list(context.MODES),
                primary="ring", actor_calls=5, predictor_calls=5, t25_observations=1)


def submit(model, retained: dict[str, context.Context], slots: list, info: dict) -> tuple:
    """Preserve the original Direct baseline. Context variants each make one get_action call."""
    direct, signed, *_ = earlier.observed(model, info, False)
    ledger = dict(direct=signed["calls"])
    result = {"direct":dict(actions=direct["nominal"])}
    for name in context.MODES[1:]:
        memory = retained[name]
        counts, hooks = earlier.monitor.budget(model)
        try:
            outcome = context.replan(model, info, memory, slots)
        finally:
            for handle in hooks:
                handle.remove()
        lengths = [item[0][1] for item in counts["predictor"]]
        check(tuple(map(len, counts.values())) == (2, 5, 5, 11) and
              lengths == ([2, 3, 3, 3, 3] if name == "short" else [3]*5)
              and model.last_direct_diagnostics["candidate_sequences"] == 0,
              "Changed Direct budget or context")
        panel = {k:v.cpu().numpy() for k, v in outcome.items()}
        check(np.array_equal(panel["actions"][:, 0], direct["nominal"][:, 0])
              and np.array_equal(panel["initial"][:, -1], direct["seen"][:, 0]),
              "A reconstructed past displaced the first actor input")
        result[name] = panel
        ledger[name] = counts
    return direct, dict(inputs=signed["inputs"], calls=ledger), result


def collect(model, env, archive, pre, base: dict, stats: np.ndarray, first: dict,
            retained: dict[str, context.Context]) -> tuple:
    slots, commands, rgb = earlier.boundary(env, archive, base, first, stats)
    live, log = {}, dict(slots=slots, inputs={}, calls={}, stored={k:c.nbytes for k,c in retained.items()})
    if slots:
        target = earlier.frames(archive, [base["starts"][i] for i in slots], 25)
        history = commands[slots, 20:].copy()
        data, signed, values = submit(model, retained, slots, earlier.input_batch(pre, rgb, target, history))
        live.update(data, rgb=rgb, history=history, target=target)
        log.update(signed)
    else:
        values = {name:dict(actions=first["actions"][:0]) for name in context.MODES}
    for item in values.values():
        item.update(earlier.complete(env, archive, base, stats, first, slots, commands, item["actions"]))
    return log, dict(live=live, **values)


def run(args) -> None:
    gpu = earlier.e1.bind_gpu()
    import eval as evaluator
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    scope = args.scope
    folder, cache = paths(scope, args.pilot)
    spec = design(gpu, scope, args.pilot)
    first_cache, index, _ = source(scope)
    clips.save(folder / "design.json", spec, args.verify)
    packet = folder / "submitted.json"
    report = dict(design=sha(folder / "design.json"), batches={})
    previous = read(packet)["batches"] if args.verify else {}
    repeats = {}
    with sdpa_kernel_context("math"):
        for task, weight in earlier.grid(scope, args.pilot):
            base, stats, seen, u = prior.starts(task, weight, scope == "nvidia")
            if scope == "nvidia":
                reference = prior.starts(task, weight)
                check(base["starts"] == reference[0]["starts"] and
                      all(np.array_equal(a, b) for a, b in zip((stats, seen, u), reference[1:], strict=True)),
                      "Renderer comparison changed the archived first plan")
            capture = read(prior.files(task, weight, scope == "nvidia")[1])["trace"]["identity_latents"]
            key = prior.kernel.name(task, weight, base["eval_seed"])
            first = earlier.parent_rows(first_cache, index, key, "direct")
            check(np.array_equal(u, first["actions"]), "Incorrect first plan")
            path = earlier.tensor_path(seen, u, "cuda")
            retained = {k:context.Context.store(path, k) for k in context.MODES[1:]}
            del path
            pre = earlier.processor(evaluator, stats)
            with prior.kernel.load_model(evaluator, task, weight) as model, prior.simulator(task) as env, \
                    h5py.File(clips.HOME/"datasets"/(TASKS[task]+".h5"), "r", swmr=True) as raw:
                archive = earlier.view(task, raw, base["starts"])
                log, rows = collect(model, env, archive, pre, base, stats, first, retained)
                earlier.check_direct(base, capture[-1], log["slots"], rows["live"], log, rows["direct"])
                delta = {}
                report["batches"][key] = earlier.write_case(cache / key, log, rows, task, args.verify,
                                                             previous.get(key), delta)
                if delta:
                    repeats[key] = delta
                print("Submitted context", scope, key, flush=True)
            del model, retained
            torch.cuda.empty_cache()
    check(spec == design(gpu, scope, args.pilot), "Changed solver or panel")
    clips.save(packet, report, args.verify)
    if args.verify:
        if repeats:
            clips.save(folder / "cube_positions.json", repeats, False)
        clips.save(packet.with_suffix(".verified.json"), dict(record=sha(packet)), False)
    print("Verified context submissions", scope, len(report["batches"]), len(context.MODES), flush=True)


if __name__ == "__main__":
    run(earlier.options(__doc__))
