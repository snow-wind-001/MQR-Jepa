"""Verify actual waypoint actions with an independent actor and full native replays."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_context as actor_check
from analysis import mqr_jepa_temporal_replan as repeat
from analysis import mqr_jepa_temporal_table as stats
from analysis import mqr_jepa_waypoint as gradients
from analysis.mqr_jepa_intact_audit import TASKS, check, digest, executed, read
from experiments import mqr_jepa_waypoint_control as run

sha, clips, prior = run.sha, run.clips, run.prior
METHODS = ("direct", *gradients.METHODS, *("raw_"+k for k in gradients.METHODS))


def certify_plan(first: dict, u: np.ndarray, key: str, name: str, source: dict) -> None:
    expected = u
    if name != "direct":
        method = name.removeprefix("raw_")
        field = method+("_nominal" if name.startswith("raw_") else "_protected")
        path = run.initial.paths(False)[1] / key / (field+".npy")
        revision = clips.load(path, source[key][field])
        check(revision.shape == u.shape and revision.dtype == u.dtype, "Bad update type")
        expected = np.add(u.astype(float), revision.astype(float)).astype(np.float32)
    check(expected.dtype == first["actions"].dtype and digest(first["actions"]) == digest(expected),
          "Wrong waypoint command")


def read_case(cache: Path, books: dict, key: str, name: str) -> tuple:
    entries = {}
    for phase in run.STAGES:
        row = books[phase]["batches"][key][name]
        entries[phase] = row["log"], repeat.read_case(cache / key / name / phase, row)
    prefix, raw = entries["reach"]
    log, act = entries["act"]
    tag, completed = entries["execute"]
    check(set(raw) == {"first","camera"} and set(act) == {"proposal"} and set(completed) == {"outcome"}
          and not tag and set(prefix) == {"slots"} and set(log) == {"calls","inputs"}, "Malformed submission")
    slots = prefix["slots"]
    camera, plan = raw["camera"], act["proposal"]
    first, result = raw["first"], completed["outcome"]
    check(set(first) == {"hits","stops","positions","actions"} and
          set(result) == {"hits","stops","positions","actions","sent"}
          and first["hits"].dtype == np.bool_ and first["hits"].shape == (len(first["actions"]),)
          and np.flatnonzero(~first["hits"]).tolist() == slots, "Unpaired prefix")
    if slots:
        check(set(camera) == {"rgb","target","history"} and set(plan) == {"seen","nominal"}
              and digest(plan["nominal"]) == digest(result["actions"]), "Unexpected Direct suffix")
    else:
        check(not camera and not plan and not log["calls"] and not log["inputs"]
              and digest(result["actions"]) == digest(first["actions"][:0]), "Post-terminal policy call")
    return first, dict(log, slots=slots), dict(**camera, **plan), result


def replay_actor(model, pre, scale: np.ndarray, log: dict, live: dict) -> dict:
    if not live:
        return dict(calls=0)
    actor_check.budget(log["calls"], "direct", len(log["slots"]), live["nominal"].shape[2])
    repeat.verify_input(model, pre, live["rgb"], live["target"], live["history"], scale,
                        log["inputs"], live["seen"], live["nominal"])
    return dict(calls=1, size=len(log["slots"]), latents=digest(live["seen"]), actions=digest(live["nominal"]))


def direct_check(base: dict, facts: dict) -> None:
    original = executed(base)
    check(facts["hits"].tolist() == base["episode_successes"]
          and facts["stops"].tolist() == base["trace"]["live_steps"] and
          all(np.array_equal(facts["sent"][i, :n], original[:n, i]) for i, n in enumerate(facts["stops"])),
          "Different Direct trajectory")


def summary(task: str, rows: dict) -> dict:
    check(set(rows) == set(METHODS), "Incomplete controls")
    result = {}
    for name, row in rows.items():
        group = dict(hits=row["hits"].tolist(), stops=row["stops"].tolist(), count=int(row["hits"].sum()),
                     delivered=digest(row["sent"]), vs_direct=repeat.common(row, rows["direct"], task),
                     ring_minus=repeat.common(rows["ring"], row, task))
        if name in gradients.METHODS:
            group["protection"] = repeat.common(row, rows["raw_"+name], task)
        result[name] = group
    return result


def interaction(records: dict, tasks: list, weights: list) -> dict:
    """Paired marginal effect of protection in ring minus the same change without memory."""
    rng = np.random.default_rng(stats.SEED)
    values, draws, report = [], [], {}

    def item(net, boot):
        counts = net.sum(1)
        return dict(net=int(net.sum()), per_weight=counts.tolist(), p=stats.flips(counts),
                    difference=float(net.mean()), interval=np.quantile(boot, [.025,.975]).tolist())

    for task in tasks:
        entries = [records[f"{task}-s{w}-e0"] for w in weights]

        def field(name):
            return np.asarray([row["summary"][name]["hits"] for row in entries], dtype=np.int64)

        delta = (field("ring")-field("raw_ring"))-(field("none")-field("raw_none"))
        sources = np.asarray(entries[0]["starts"])[:, 0]
        trial = stats.bootstrap(delta[..., None], sources, rng, stats.RESAMPLES)[:, 0]
        report[task] = item(delta, trial)
        draws.append(trial)
        values.append(delta)
    report["all"] = item(np.concatenate(values, 1), np.mean(draws, 0))
    return report


def validate(args) -> None:
    gpu = args.stage == "model"
    if gpu:
        device = prior.e1.bind_gpu()
        import eval as evaluator
        import h5py
        import hdf5plugin  # noqa: F401
        from sdpa_policy import sdpa_kernel_context

        pre, _ = repeat.image.preprocess()
    folder, cache = run.paths(args)
    spec = run.design(args)
    if gpu:
        check(device == spec["runtime"]["gpu"], "Unexpected inference device")
    check(spec == read(folder / "design.json") and list(run.ARMS) == list(METHODS), "Changed study")
    books = run.predecessors(folder, "execute", bool(args.pilot))
    submitted = run.checked(folder / "execute.json", bool(args.pilot))
    check(submitted["previous"] == run.links(folder, books)
          and submitted["design"] == sha(folder / "design.json"), "Unverified executions")
    books["execute"] = submitted
    sources = run.source()
    report = dict(design=sha(folder / "design.json"), manifests=run.links(folder, books), batches={})
    model_record = folder / "model.json"
    if not gpu:
        approval = run.checked(model_record, bool(args.pilot))
        check(approval["design"] == report["design"] and approval["manifests"] == report["manifests"],
              "Missing independent Direct suffix check")
        report["model"] = sha(model_record)
    cpu_cube = args.scope == "cube" and not gpu
    records = {}
    with run.paired.paired_reset() if cpu_cube else nullcontext() as trace, \
            sdpa_kernel_context("math") if gpu else nullcontext():
        for task, w in spec["grid"]:
            key, base, scale, seen, u = run.inputs(args.scope, task, w)
            check(all(set(b["batches"][key]) == set(METHODS) for b in books.values()), "Missing method")
            detail = report["batches"][key] = {}
            items = {}
            if gpu:
                with prior.kernel.load_model(evaluator, task, w) as model, h5py.File(
                        clips.HOME / "datasets" / (TASKS[task]+".h5"), "r", swmr=True) as archive:
                    view = run.fork.view(task, archive, base["starts"])
                    repeat.verify_archive(pre, base, view, scale, seen, u, model)
                    for name in METHODS:
                        first, log, live, _ = read_case(cache, books, key, name)
                        certify_plan(first, u, key, name, sources)
                        detail[name] = replay_actor(model, pre, scale, log, live)
                del model
                torch.cuda.empty_cache()
            else:
                with run.world(task, base) as (env, archive):
                    for name in METHODS:
                        first, log, live, row = read_case(cache, books, key, name)
                        certify_plan(first, u, key, name, sources)
                        if cpu_cube and not args.pilot:
                            for stage, label, part in (("reach","first",first), ("execute","outcome",row)):
                                track = read(folder / (stage+"_positions.json"))[key][name]
                                repeat.prefix.audit_cube(cache / key / name / stage, {label:part}, track)
                        detail[name] = repeat.physical(env, archive, base, first, log,
                                                       dict(live=live, policy=row), scale)
                        if name == "direct":
                            direct_check(base, row)
                        items[name] = row
                        print("Rebuilt native waypoint", key, name, flush=True)
                if not args.pilot:
                    records[f"{task}-s{w}-e0"] = dict(starts=base["starts"], original=key, summary=summary(task, items))
            print("Verified waypoint cell", key, args.stage, flush=True)
    if cpu_cube:
        report["resets"] = trace
    check(all(b["batches"].keys() == report["batches"].keys() for b in books.values())
          and spec == run.design(args) and report["manifests"] == run.links(folder, books)
          and sources == run.source(), "Changed inputs")
    if gpu:
        run.initial.save(model_record, report, args.verify)
    elif not args.pilot:
        tasks, weights = [sorted(set(v)) for v in zip(*spec["grid"])]
        table = stats.table(records, tasks, weights, [0], list(METHODS))
        report.update(table, cells=records, interaction=interaction(records, tasks, weights))
        run.initial.save(folder / "outcomes.json", report, args.verify)
    print("Verified waypoint audit", args.stage, args.scope, len(spec["grid"]), len(METHODS), flush=True)


if __name__ == "__main__":
    validate(run.options(__doc__, ("model", "physical")))
