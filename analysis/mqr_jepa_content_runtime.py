"""Verify the causal content controller on the nominal raw views and actual live queues."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_content_update as audit
from analysis.mqr_jepa_frame_controller import eligible, check_requests
from analysis.mqr_jepa_intact_audit import check, digest, read
from mqr.jepa import content_runtime as live

run, sha = audit.run, audit.sha
src, sim, plan = run.src, run.sim, run.plan


def isolated(fields: dict, keys: tuple[str, ...]) -> dict:
    """Copy only the nominal branch out of the multi-branch replay archive."""
    return {key: fields[key][:, 0].copy() for key in keys}


def first(q: live.ContentRuntime, nominal: live.DirectPlan, images: tuple, prefix: dict) -> tuple:
    n = len(nominal.start)
    check(q.plan(np.arange(n, dtype=np.int64), nominal, *images) is None, "Unexpected first update")
    cost = q.storage
    codes = q._first.contents
    eligible(prefix["success"], prefix["stop"])
    check_requests(q._nominal, prefix["sent"], prefix["stop"])
    for i in range(25):
        slots = np.flatnonzero(prefix["stop"] > i)
        u = prefix["sent"][:, i].copy()
        check(np.array_equal(q.send(u, slots), u), "Changed first plan")
    return codes, cost


def second(q: live.ContentRuntime, current: np.ndarray, slots: np.ndarray, y: dict, scale: np.ndarray,
           prefix: dict, targets: np.ndarray) -> tuple:
    check(np.array_equal(slots, eligible(prefix["success"], prefix["stop"])), "Invalid survivor set")
    if not len(slots):
        return None, q.storage
    proposal = live.DirectPlan(y["start"][slots], y["target"][slots], y["paths"][slots],
                               y["requests"][slots], prefix["sent"][slots, -5:])
    summary = q.plan(slots, proposal, current, targets[slots])
    check(q.storage["memory"] == 0 and np.array_equal(src.inverse_transform(proposal.blocks, scale),
          y["commands"][slots]), "Stale first state or different Direct scale")
    return {k: run.parent.array(t) for k, t in summary._asdict().items()}, q.storage


def issued(q: live.ContentRuntime, slots: np.ndarray, choice: np.ndarray, nominal: np.ndarray,
           results: dict) -> tuple[str, int]:
    """Only the chosen stops determine which slots must be checked on each subsequent step."""
    stop = results["stop"][slots, choice]
    sent = results["sent"][slots, choice]
    hits = results["success"][slots, choice]
    check(hits.dtype == np.bool_ and ((stop > 25) & (stop <= 50)).all()
          and (hits | (stop == 50)).all(), "Invalid selected stop")
    recorded = np.zeros_like(sent)
    for i in range(25):
        active = stop > i+25
        ids = slots[active]
        request = np.full_like(nominal[:, 0], np.nan)
        request[ids] = nominal[ids, i]
        returned = q.send(request, ids)
        mask = np.ones(len(returned), bool)
        mask[ids] = False
        check(np.isnan(returned[mask]).all(), "Response to a stopped slot")
        recorded[active, i] = returned[ids]
    check(digest(sent) == digest(recorded) and q.time == 50, "Wrong selected commands or post-stop padding")
    return digest(recorded), int((stop-25).sum())


def check_task(args) -> None:
    gpu = run.fit.bind()
    import h5py
    import hdf5plugin  # noqa: F401

    cfg = run.upstream(args)
    folder, cache, book = audit.signature(cfg)
    check(gpu == read(folder/"design.json")["gpu"], "Device changed")
    if not cfg.pilot:
        check(read(folder/"outcomes.verified.json") == dict(record=sha(folder/"outcomes.json")),
              "Full replay requires both audits")
    _, raw_path, raw, signatures = audit.signed(cfg)
    outcomes = read(folder/"outcomes.json")
    check(outcomes["choices"] == sha(folder/"choices.json") and outcomes["physical"] == signatures,
          "Different reviewed decisions or physics")
    sources, path, planned = sim.inputs(cfg)
    _, prefix_path, log, _, late_path, late = run.finish.context(cfg)
    scale = np.asarray(sources["scale"])
    files = [Path(__file__), Path(live.__file__), Path(run.__file__), Path(audit.__file__),
             ROOT/"analysis/mqr_jepa_frame_controller.py",
             ROOT/"mqr/jepa/frame_controller.py", ROOT/"test_mqr_jepa_content_runtime.py",
             ROOT/"analysis/mqr_jepa_content_runtime_protocol.md", folder/"choices.json", folder/"outcomes.json"]
    def library():
        return {str(f.relative_to(ROOT)): sha(f) for f in files}
    spec = library()
    records = {}
    with h5py.File(src.HOME/"datasets"/(src.TASKS[args.task]+".h5"), "r", swmr=True) as archive:
        for k, _, sl in run.physical.batches(cfg.pilot):
            start, goal, history = src.visible(archive, sources["origins"][sl], scale.shape[1])
            record = planned["batches"][k]
            check(digest(start) == record["log"]["pixels"] and digest(goal) == record["log"]["target"],
                  "Unmatched source")
            def field(name):
                return src.clips.load(path/k/(name+".npy"), record["arrays"][name])
            check(digest(history) == digest(field("history")), "Unmatched history")
            input0 = live.DirectPlan(field("start"), field("goal"), field("paths")[:,0].copy(),
                                     field("requests")[:,0].copy(), history)
            controllers = [live.ContentRuntime(scale, len(history), mode=name) for name in live.update.METHODS]
            pre_fields = ("stop","success","sent","frames")
            data = isolated(plan.get(prefix_path/(k+".npz"), log["batches"][k]["arrays"], pre_fields), pre_fields)
            first_values = [first(q, input0, (start, goal), data) for q in controllers]
            active = ~data["success"]
            slots = eligible(data["success"], data["stop"])
            post_fields = ("start","target","paths","requests","commands")
            y = isolated(plan.get(late_path/(k+".npz"), late["batches"][k]["arrays"], post_fields), post_fields)
            image = data["frames"][slots, -1]
            solutions = [second(q, image, slots, y, scale, data, goal) for q in controllers]
            # After all controls commit, read the previous decisions, then the physically executed suffixes.
            saved = run.fit.retrieve(cache/(k+".npz"), book["batches"][k])
            check(np.array_equal(active, saved["active"]), "Changed early terminations")
            if len(slots):
                check(all(digest(c[slots]) == digest(saved["raw_codes"][:,:2]) for c, _ in first_values)
                      and digest(live.image_code(image)) == digest(saved["raw_codes"][:,2])
                      and digest(live.alternatives(y["requests"][slots])) == digest(saved["raw_requests"]),
                      "Different image code or proposals")
                for j, (fields, _) in enumerate(solutions):
                    for name, value in fields.items():
                        check(digest(value) == digest(saved["raw_"+name][:,j]), f"Different {name} in {k}")
            results = plan.get(raw_path/(k+".npz"), raw["batches"][k]["arrays"], ("stop","sent","success"))
            commands = {}
            for j, (q, (fields, _)) in enumerate(zip(controllers, solutions, strict=True)):
                chosen = fields["choice"] if fields else np.empty(0, np.int64)
                h, count = issued(q, slots, chosen, y["commands"], results)
                commands[live.update.METHODS[j]] = dict(actual=h, requests=count)
            records[k] = dict(n=len(history), active=len(slots), first=first_values[0][1],
                              second=solutions[0][1], methods=commands)
            print("Rebuilt raw content queues", args.task, k, flush=True)
    check(book["batches"].keys() == records.keys() and spec == library(), "Incomplete or changed replay")
    dest = folder/(f"runtime{args.pilot}" if args.pilot else "runtime")
    sim.write(dest/"queues.json", dict(files=spec, references=signatures, records=records, gpu=gpu), args.verify)
    print("Verified content controllers", args.task, len(records), flush=True)


if __name__ == "__main__":
    check_task(run.options(__doc__))
