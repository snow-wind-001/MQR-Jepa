"""Run the registered Reacher residual observer in the original E1 or E5 World."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from itertools import product
from pathlib import Path
import sys
import time
from typing import NamedTuple
from unittest.mock import patch

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_e5_runtime as paper


def options(audit: bool = False) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("audit", "controls", "aggregate") if audit
                   else ("world", "choices", "execution"))
    p.add_argument("--version", choices=("e1", "e5", "both"), required=True)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.pilot < 0 or (args.phase == "aggregate") != (args.version == "both"):
        p.error("Use both versions only for joint aggregation")
    return args


if __name__ == "__main__":
    flags = options()
    if flags.phase == "world" and flags.version == "e5":
        gpu, runtime = paper.device(), paper.start()

from analysis.mqr_jepa_intact_audit import check, digest, executed, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_coast_confirmation as confirmation
from experiments import mqr_jepa_marker_live as e1_live
from experiments import mqr_jepa_marker_panel as panel
from experiments import mqr_jepa_second_panel as prior
from mqr.jepa.coast_runtime import CoastRuntime

src, history, study = confirmation.src, prior.history, prior.study
counts, sha, seal, signed = prior.counts, prior.sha, prior.seal, prior.signed
TASK, CAMERA = "reacher", "nvidia"
VERSIONS = ("e1", "e5")
NAMES = ["direct", *confirmation.audit.METHODS]
PHASES = ("world", "choices", "audit", "execution", "controls")


class Case(NamedTuple):
    key: str
    base: dict
    origin: dict
    first: np.ndarray
    slots: np.ndarray
    rgb: np.ndarray
    goal: np.ndarray
    obs: dict
    baseline: dict


def paths(args) -> tuple[Path, Path]:
    cache = src.HOME / "cache/coast-public"
    if args.pilot:
        cache = cache / f"pilot{args.pilot}"
        return cache / args.version, cache / args.version / "cache"
    return counts.BASE / "coast_public" / args.version, cache / "formal" / args.version


def grid(pilot: int) -> list:
    return [(0, 34031)] if pilot else list(product(counts.WEIGHTS, counts.DRAWS))


def source(args) -> tuple:
    folder, cache = history.locations(args.version, TASK, args.pilot)
    label = history.GROUPS[args.version]
    if args.pilot:
        return folder, cache, dict(backend=CAMERA), ""
    return folder, cache, read(folder / "design.json")["design"], counts.SIGNATURES[label, CAMERA]


def design(args) -> dict:
    folder, _, _, stamp = source(args)
    files = [Path(__file__), ROOT / "analysis/mqr_jepa_coast_public.py",
             ROOT / "analysis/mqr_jepa_coast_public_protocol.md",
             ROOT / "test_mqr_jepa_coast_public.py", ROOT / "mqr/jepa/coast_runtime.py",
             ROOT / "mqr/jepa/marker_runtime.py", ROOT / "mqr/jepa/coast_observer.py",
             ROOT / "mqr/jepa/coast.py", ROOT / "mqr/jepa/temporal_trust.py",
             ROOT / "mqr/jepa/orthogonal_innovation.py", ROOT / "analysis/mqr_jepa_second_panel.py",
             ROOT / "analysis/mqr_jepa_secant_physics.py", ROOT / "analysis/mqr_jepa_marker_panel.py",
             ROOT / "experiments/mqr_jepa_e5_live.py", ROOT / "experiments/mqr_jepa_e5_study.py"]
    files += [Path(v.__file__) for v in (confirmation, confirmation.audit, confirmation.audit.estimates,
              confirmation.observer, paper, study, study.fork, study.prior, history, e1_live,
              e1_live.base, panel, prior, prior.physics, src, counts)]
    anchor = src.BASE / "confirmation/controls"
    report = signed(anchor / "effects.json")
    check(report["source"] == sha(anchor / "submitted.json")
          and signed(anchor / "submitted.json")["design"] == sha(anchor / "design.json")
          and all(s["comparisons"]["direct"]["holm"] < .05 and s["comparisons"]["direct"]["net"] > 0
                  for s in report["summary"]["versions"].values()), "Failed independent confirmation")
    for d in (anchor, src.BASE / "observer"):
        check(all(sha(ROOT / f) == h for f, h in read(d / "design.json")["files"].items()),
              "Observer or replay changed")
    evidence = {p.name: sha(p) for p in (folder / f"{s}{j}-reacher.json"
                for s in ("world", "branch") for j in (1, 2))}
    if not args.pilot:
        label = history.GROUPS[args.version]
        root, meta, _, _, _ = counts.inputs(label, CAMERA)
        receipt = signed(root / "recount.json")
        check(root == folder and receipt["inputs"] == meta and receipt["code"] == sha(Path(counts.__file__)),
              "Reference World has no valid recount")
        evidence["recount"] = sha(root / "recount.json")
    return dict(version=args.version, pilot=args.pilot, camera=CAMERA, methods=NAMES, primary="ring",
                pairs=[list(k) for k in grid(args.pilot)], parent=stamp, evidence=evidence,
                anchor=sha(anchor / "effects.json"), seed=268279, draws=10000, budget=50,
                files={str(p.relative_to(ROOT)): sha(p) for p in files})


def load(args, f, w: int, d: int) -> Case:
    """Rebuild the two actual Direct calls from archived inputs, with no rollout feedback."""
    folder, cache, cfg, stamp = source(args)
    key = study.kernel.name(TASK, w, d)
    base, identity, scale, initial, nominal = study.references(cfg, TASK, w, d, f, bool(args.pilot))
    if args.pilot:
        check(base["split"] == "dev", "Unexpected wiring data")
    stages = [history.archived(folder, f"branch{j}", TASK, key, stamp)["stages"] for j in (1, 2)]
    e5 = args.version == "e5"
    _, head = history.verified.load_group(cache / key, "origin" if e5 else "first", *stages, TASK)
    log, tail = history.verified.load_group(cache / key, "direct", *stages, TASK)
    direct, live = tail["direct"], tail["live"]
    ix = np.asarray(log["slots"], np.int64)
    if e5:
        origin, repeat = [history.archived(folder, f"world{j}", TASK, key, stamp)["rows"]["direct"]
                          for j in (1, 2)]
        study.kernel.matched(origin, repeat)
        initial, nominal = (head["live"][k] for k in ("seen", "nominal"))
        check(origin["starts"] == base["starts"] and np.array_equal(scale, origin["scale"])
              and origin["method"] == "direct", "Unpaired paper control")
        for entry, inputs in zip(origin["trace"]["updates"], [head["live"], live][:1+int(bool(len(ix)))],
                                 strict=True):
            check(all(entry[k]["sha256"] == digest(inputs[k]) for k in ("seen", "nominal")),
                  "Different paper trajectory")
    else:
        origin = base
        study.fork.check_direct(base, identity["trace"]["identity_latents"][-1], log["slots"], live, log, direct)
    check(digest(nominal) == digest(head["direct"]["actions"])
          and np.array_equal(direct["stops"].clip(max=25), head["direct"]["stops"])
          and np.array_equal(ix, np.flatnonzero(direct["stops"] > 25)), "Changed prefix")
    plan = history.complete(nominal, direct["actions"], ix.tolist(), scale, direct["stops"], direct["sent"])
    sent = executed(origin)
    check(origin["trace"]["live_steps"] == direct["stops"].tolist()
          and origin["episode_successes"] == direct["hits"].tolist()
          and all(digest(sent[:t, j]) == digest(plan[j, :t]) for j, t in enumerate(direct["stops"])),
          "Direct outcome or actions changed")
    reader = history.verified.replay
    rgb, goal = (reader.images(f, base["starts"], t) for t in (0, 25))
    past = reader.history(f, base["starts"], 2)
    check(digest(past) == origin["trace"]["initial_history_sha256"], "Different start history")
    if len(ix):
        check(digest(live["target"]) == digest(goal[ix]) and digest(live["history"]) == digest(plan[ix, 20:25])
              and digest(live["nominal"]) == digest(direct["actions"]), "Different visible endpoint")
    else:
        check(not live, "Unexpected second solve")
    first = plan[:, :25]
    obs = dict(slots=ix, initial=initial, nominal=nominal, history=past, command=first,
               current=live.get("seen", initial[:0]), queue=plan[ix, 25:], observed=live.get("rgb", rgb[:0]))
    return Case(key, base, origin, first, ix, rgb, goal, obs, direct)


def entries(args):
    with h5py.File(src.SOURCE, "r", swmr=True) as f:
        for w, d in grid(args.pilot):
            yield f, load(args, f, w, d)


def paper_world(rt, model, f, inputs: dict, scale: np.ndarray) -> tuple:
    """Tap the already computed paper Direct path, downstream of its actual solver."""
    from experiments import mqr_jepa_e5_live as live
    original, capture = live.policy_class, live.control.capture

    def build(rt, method, trace):
        check(method == "direct", "Unexpected paper method")

        class Session(original(rt, method, trace)):
            def __init__(self, policy, initial_history):
                super().__init__(policy, initial_history)
                s = policy.process["action"].scaler
                self.queue = CoastRuntime(np.stack((s.mean_, s.scale_)), len(initial_history))
                self.frames = None
                take = policy.get_action

                def deliver(*args, **kwargs):
                    requested = take(*args, **kwargs)
                    start = time.perf_counter_ns()
                    actual = self.queue.send(requested, self.live)
                    trace["_timing"][-1]["fifo_ns"].append(time.perf_counter_ns() - start)
                    return actual

                policy.get_action = deliver

            def get_action(self, info_dict, **kwargs):
                check(self.t == self.queue.time, "Paper queue advanced without a request")
                if self.t in (0, 25):
                    self.frames = tuple(np.asarray(info_dict[k]) for k in ("pixels", "goal"))
                    check(all(x.shape == (len(self.history), 1, 224, 224, 3) and x.dtype == np.uint8
                              for x in self.frames), "Unexpected camera stream")
                try:
                    return super().get_action(info_dict, **kwargs)
                finally:
                    self.frames = None

            def propose(self, inputs, horizon):
                paths = []

                def record(*args, **kwargs):
                    result = capture(*args, **kwargs)
                    paths.append(result[0])
                    return result

                with patch.object(live.control, "capture", record):
                    nominal = super().propose(inputs, horizon)
                (path,) = paths
                check(torch.equal(path.command, nominal), "Upstream action changed")
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                x, g = (frame[self.live, -1] for frame in self.frames)
                past = self.history[self.live]
                adjustment = self.queue.plan(self.live, path, past, x, g)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns()-start)*1.e-6
                trace["_timing"][-1].update(coast_ms=elapsed, fifo_ns=[])
                trace["updates"][-1].update(storage=self.queue.storage(), images=dict(pixels=digest(x), goal=digest(g)),
                    history=digest(past), update=None if adjustment is None else
                    {k:live.base.pack(v) for k,v in adjustment._asdict().items()})
                return nominal

        return Session

    with patch.object(live, "policy_class", build):
        return live.evaluate(rt, model, f, inputs, scale, "direct", 1, True)


def align(case: Case, row: dict, version: str) -> None:
    """Match the original solver and every currently executed live primitive."""
    trace, old = row["trace"], case.origin["trace"]
    e1_live.base.reset.validate(row)
    check(all(row[k] == case.origin[k] for k in ("task", "train_seed", "eval_seed", "n_eval", "starts"))
          and row["method"] == "coast-ring" and row["nominal_version"] == version
          and all(trace[k] == old[k] for k in ("initial_history_sha256", "action_statistics_sha256",
                                               "first_plan_executed_sha256"))
          and digest(np.asarray(row["scale"])) == old["action_statistics_sha256"],
          "Changed evaluation or first actions")
    camera = row["camera"]
    check(set(camera) == {"gl", "model", "calls", "instances"} and camera["instances"] == 100
          and camera["calls"] == 100 + sum(trace["live_steps"]), "Incomplete camera accounting")
    if version == "e1":
        check(all(trace[k] == old[k] for k in ("solver_calls", "module_inputs")), "E1 Direct was modified")
    else:
        original = case.origin["camera"]
        check(all(camera[k] == original[k] for k in ("model", "gl", "instances"))
              and original["calls"] == 100 + sum(old["live_steps"]), "Different paper renderer")
        for a, b in zip(trace["updates"], old["updates"], strict=True):
            check(all(a[k] == v for k, v in b.items()), "E5 Direct was modified")
    stops = np.asarray(trace["live_steps"])
    actual = executed(row)
    hits = np.asarray(row["episode_successes"], bool)
    check(stops.shape == hits.shape == (100,) and len(actual) == stops.max() <= 50
          and np.all((stops >= 1) & ((stops == 50) | hits))
          and np.array_equal(np.minimum(stops, 26), np.minimum(case.baseline["stops"], 26))
          and len(trace["updates"]) == 1+int(len(case.slots) > 0), "Early termination mismatch")
    for j, log in enumerate(trace["updates"]):
        slots = case.slots if j else np.arange(100)
        obs = case.obs
        z = obs["current"] if j else obs["initial"]
        u = case.baseline["actions"] if j else obs["nominal"]
        past = case.first[slots, -5:] if j else obs["history"]
        pixels = obs["observed"] if j else case.rgb
        check(log["slots"] == slots.tolist() and log["seen"]["sha256"] == digest(z)
              and log["nominal"]["sha256"] == digest(u) and log["history"] == digest(past)
              and log["images"] == dict(pixels=digest(pixels), goal=digest(case.goal[slots]))
              and (log["update"] is None) == (j == 0), "Different input path or history")
        if j:
            q = study.unpack_array(log["update"]["command"])
            check(q.shape == obs["queue"].shape and digest(q[:, 5:]) == digest(obs["queue"][:, 5:])
                  and np.linalg.norm(q[:, :5]-obs["queue"][:, :5], axis=2).max() < .120001,
                  "Unregistered intervention")
        else:
            q = obs["command"]
        for k, i in enumerate(slots):
            n = min(25, stops[i]-j*25)
            check(digest(actual[25*j:25*j+n, i]) == digest(q[k, :n]), "Primitive delivery mismatch")


def world(args, cache: Path, settings: dict) -> dict:
    e5 = args.version == "e5"
    if e5:
        from experiments import mqr_jepa_e5_study as paper_study
        device, context = gpu, nullcontext()
        prepare = lambda w: paper_study.frozen(runtime, TASK, w)
    else:
        device = study.e1.bind_gpu()
        import eval as evaluator
        from sdpa_policy import sdpa_kernel_context
        context = sdpa_kernel_context("math")
        prepare = lambda w: study.kernel.load_model(evaluator, TASK, w)
    import cv2
    cv2.setNumThreads(1)
    check(device == read(src.BASE / "observer/design.json")["gpu"], "Changed GPU")
    cells = {}
    cfg = source(args)[2]
    with h5py.File(src.SOURCE, "r", swmr=True) as f, context:
        for w, d in grid(args.pilot):
            base, _, scale = study.references(cfg, TASK, w, d, f, bool(args.pilot))[:3]
            inputs = panel.inputs(base)
            with prepare(w) as model:
                if e5:
                    row, timing = paper_world(runtime, model, f, inputs, scale)
                else:
                    with patch.object(e1_live, "MarkerRuntime", CoastRuntime):
                        row, timing = e1_live.evaluate(evaluator, model, inputs, scale, 1, True, f)
                    for call in timing:
                        call["coast_ms"] = call.pop("marker_ms")
            row.update(nominal_version=args.version, method="coast-ring")
            case = load(args, f, w, d)
            align(case, row, args.version)
            p = cache / "world" / (case.key + ".json")
            if args.verify:
                study.kernel.matched(read(p), row)
            seal(p, row, args.verify)
            cells[case.key] = sha(p)
            log = cache / ("timing2" if args.verify else "timing1") / p.name
            seal(log, timing, False)
            print("Verified live residual correction", args.version, case.key, flush=True)
    return cells


def record(cache: Path, item: Case, stage: dict, version: str) -> dict:
    p = cache / "world" / (item.key + ".json")
    check(sha(p) == stage[item.key], "Changed World")
    row = signed(p)
    align(item, row, version)
    return row


def estimates(item: Case, row: dict, values: dict) -> np.ndarray:
    """Require full identity of the submitted primary and the deployed observer."""
    n = len(item.slots)
    if n:
        update = row["trace"]["updates"][1]["update"]
        fields = {k: x if k in ("valid", "bend") else x[:, 0]
                  for k,x in values.items() if k != "plans"}
        fields["command"] = values["plans"][:, 0, 0]
        check(fields.keys() == update.keys(), "Missing observer diagnostics")
        for k, x in fields.items():
            a = study.live.payload(update[k], x.shape, x.dtype.str)
            check(digest(x) == digest(a), "Online observer differs from replay: " + k)
    queues = np.concatenate((item.obs["queue"][:, None], values["plans"][:, 0]), axis=1)
    check(queues.shape == (n, len(NAMES), 25, 2) and queues.dtype == np.float32
          and np.isfinite(queues).all() and digest(queues[:, NAMES.index("recent")]) == digest(queues[:, 0]),
          "Unrecognized requests or recent law")
    return queues


def choices(args, cache: Path, rows: dict) -> dict:
    paper.device()
    data = {}
    for _, item in entries(args):
        row = record(cache, item, rows, args.version)
        x = confirmation.observer.visible_inputs(item.obs, item.rgb)
        values = confirmation.predict(x, "cuda:0")
        q = estimates(item, row, values)
        data[item.key] = dict(inputs={k:digest(v) for k,v in x.items()}, slots=item.slots.tolist(),
                              arrays=src.put(cache / "choices" / item.key, values, args.verify),
                              commands=digest(q))
        print("Committed alternative plans", item.key, flush=True)
    return data


def recover(cache: Path, item: Case, row: dict, plans: dict) -> tuple:
    entry = plans[item.key]
    values = src.load(cache / "choices" / item.key, entry["arrays"])
    q = estimates(item, row, values)
    check(entry["commands"] == digest(q) and item.slots.tolist() == entry["slots"], "Changed submitted plan")
    return values, q


def replay(env, f, item: Case, commands: np.ndarray) -> dict:
    """Reuse only identical full suffix bytes inside one source slot."""
    rows, lookup = [], []
    active = dict(zip(item.slots.tolist(), commands, strict=True))
    for i, start in enumerate(item.base["starts"]):
        initial = prior.native.initial(TASK, f, start)
        owners = prior.owners(active[i]) if i in active else np.zeros(len(NAMES), np.int16)
        idx = {}
        for j, representative in enumerate(owners):
            if j == representative:
                u = np.vstack((item.first[i], active[i][j])) if i in active else item.first[i]
                entry = prior.trajectory(env, TASK, initial, item.base["eval_seed"], i, u)
                check((entry["stop"] > 25) == (i in active), "Different stopping in prefix")
                idx[j] = len(rows)
                rows.append(entry)
        lookup.append([idx[k] for k in owners])
    return dict(lookup=np.asarray(lookup, np.int32), **{k:np.stack([r[k] for r in rows]) for k in rows[0]})


def execution(args, cache: Path, stages: dict) -> dict:
    data = {}
    with prior.native.simulator(TASK) as env:
        for f, item in entries(args):
            row = record(cache, item, stages["world"], args.version)
            _, q = recover(cache, item, row, stages["choices"])
            check(digest(q) == stages["audit"][item.key]["commands"], "Missing independent estimate")
            results = replay(env, f, item, q)
            data[item.key] = src.put(cache / "execution" / item.key, results, args.verify)
            print("Replayed registered plans", item.key, flush=True)
    return data


def parents(folder: Path, settings: dict, phase: str) -> tuple:
    check(read(folder / "design.json") == settings, "Design or code changed")
    signatures, cells = {"design":sha(folder / "design.json")}, {}
    for name in PHASES[:PHASES.index(phase) if phase in PHASES else len(PHASES)]:
        p = folder / (name + ".json")
        stage = signed(p)
        check(stage["parents"] == signatures
              and set(stage["cells"]) == {study.kernel.name(TASK, *pair) for pair in settings["pairs"]},
              "Stale, missing or incomplete stage")
        cells[name] = stage["cells"]
        signatures[name] = sha(p)
    return signatures, cells


def pipeline(args, auditor=None) -> None:
    if args.phase == "aggregate":
        auditor.aggregate(args)
        return
    folder, cache = paths(args)
    cfg = design(args)
    if args.phase == "world" and not args.verify:
        seal(folder / "design.json", cfg, False)
    ledger, stages = parents(folder, cfg, args.phase)
    if args.phase == "world":
        cells = world(args, cache, cfg)
    elif args.phase == "choices":
        cells = choices(args, cache, stages["world"])
    elif args.phase == "execution":
        cells = execution(args, cache, stages)
    else:
        cells = auditor.run_stage(args, cache, stages)
    seal(folder / (args.phase+".json"), dict(parents=ledger, cells=cells), args.verify)
    print("Verified Reacher residual observer", args.phase, args.version, len(cells), flush=True)


if __name__ == "__main__":
    pipeline(flags)
