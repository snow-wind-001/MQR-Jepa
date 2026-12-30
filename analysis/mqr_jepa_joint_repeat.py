"""Independent gradient, finite-difference contact, trajectory and source-level checks."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_adjoint_control as backward
from analysis import mqr_jepa_contact_repeat as paired
from analysis import mqr_jepa_joint_control as dev
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_joint_repeat as run
from experiments import mqr_jepa_joint_world as online

fit, sha, ARMS = run.fit, run.sha, run.dev.ARMS


def verify_first(b: run.Batch, history: np.ndarray, fields: dict, adj: dict, actor: dict, scale,
                 params: dict, limit: float, coeff: dict) -> dict:
    """Recompute the two JEPA plans and the individual response Jacobians separately."""
    past = scale.transform(history.reshape(-1, 2)).reshape(len(history), 10)
    args = [torch.as_tensor(v, device=fit.DEVICE) for v in (fields["start"], fields["goal"], past)]
    out = {}
    for kind, data in (("adjoint_frozen", adj), ("adjoint_ring", actor)):
        reader = backward.Checker(kind, b.controllers[0], data, dict(calls=[dict(backward=1)]))
        prediction = reader.plan(b.model, *args, method=kind)
        check(len(reader.diagnostics) == 1 and np.array_equal(prediction.actions.cpu().numpy(), data["first"]),
              "Changed first derivatives")
        if kind == "adjoint_frozen":
            check(np.array_equal(prediction.prediction.cpu().numpy(), fields["path"])
                  and np.array_equal(data["first_proposed"], fields["commands"]), "Different linearization point")
        out[kind] = reader.diagnostics[0]["derivative_error"]
    for k in run.dev.METHODS.values():
        _, proof = paired.check_path.derivatives(k, fields, history, params, limit, coeff["boundary"])
        out[k] = proof["derivative"]
    return out


@torch.no_grad()
def cell(b: run.Batch, data: dict, archive, pool, parameters: dict, coeff: dict) -> tuple:
    run.matching(b, data)
    scale = run.old.scaler(b.fact, b.original)
    stats = np.stack([scale.mean_, scale.scale_])
    limit = float(np.sqrt(np.square(stats[1]).mean()))
    first, adj, actor, fields = run.initial(b)
    starts = b.fact["starts"]
    x, goal, private, history = dev.replay.reconstruct(run.dev.restricted.selected(archive, starts), starts)
    check(stats.tolist() == data["scale"] and limit == data["limit"]
          and digest(history) == b.fact["initial_history_sha256"], "Foreign observation or units")
    nominal, visual = dev.patch.vision.verify(b.model, b.processor, scale, x, goal, history, first, fields,
                                               b.nets.actuator.readers, ("late",))
    check(np.array_equal(nominal, fields["nominal"]), "Wrong initial plan")
    gradient = verify_first(b, history, fields, adj, actor, scale, parameters, limit, coeff)
    decisions = fit.retrieve(b.folder/"decision.npz", data["decision"])
    metrics = dev.verify_plans(data, adj, actor, fields, decisions)
    results, errors, second = {}, {}, 0.
    for prefix, receipt in data["prefixes"].items():
        issued = decisions["motor_"+prefix]
        after = fit.retrieve(b.folder/("after_"+prefix+".npz"), receipt["after"])
        slots = after["slots"]
        calls = receipt["calls"]
        check(calls[0] == first and len(calls) == 1+bool(len(slots)), "Changed calls")
        seen = None
        for name, (opening, late) in ARMS.items():
            if opening != prefix:
                continue
            item = results[name] = fit.retrieve(b.folder/(name+".npz"), data["arms"][name])
            rgb, errors[name] = dev.patch.delivery(private, b.draw, pool, issued, after, item)
            if name == "frozen":
                run.old.check_direct(b.group, b.weight, b.draw, b.original, calls, fields, after, item)
            if not len(slots):
                continue
            previous = issued[slots, -5:].copy()
            if seen is None:
                proposed, gap = dev.patch.vision.verify(b.model, b.processor, scale, rgb, goal[slots], previous,
                                                        calls[1], after, b.nets.actuator.readers, ("late",))
                visual = max(visual, gap)
                seen = rgb
            check(np.array_equal(seen, rgb), "A second action changed the first observation")
            gap, _ = dev.patch.validate_plan(after, "late" if late else "off", previous, proposed,
                                             item["plan"], coeff, {}, limit)
            second = max(second, gap)
    rows = dev.rows(results, errors, dict(weight=b.weight, draw=b.draw), starts)
    return rows, dict(primary=metrics["joint"], visual=visual, second=second, differential=gradient)


def score(rows: list, spec: dict) -> dict:
    ordered = sorted(rows, key=lambda r:(r["weight"], r["draw"], r["slot"]))
    expected = [(w, d, i, e, t) for w in TRAIN for d in sorted(spec["draws"])
                for i,(e,t) in enumerate(spec["inputs"][str(d)]["starts"])]
    encoded = [(r["weight"], r["draw"], r["slot"], r["source"], r["start"]) for r in ordered]
    n = len(rows)//3
    ids = np.asarray([r["source"] for r in ordered[:n]])
    check(expected == encoded and len(np.unique(ids)) == spec["origins"]
          and all(r["arms"].keys() == ARMS.keys() for r in ordered), "Unpaired test")
    y, counts, early = {}, {}, {}
    for k in ARMS:
        entries = [r["arms"][k] for r in ordered]
        y[k] = np.asarray([a["success"] for a in entries], int).reshape(3, n)
        t = np.asarray([a["stop"] for a in entries])
        check(np.isin(y[k], (0,1)).all() and np.all((1<=t) & (t<=50))
              and np.all((t==50) | (y[k].ravel()==1)), "Wrong stopping criterion")
        early[k] = (t<=25).astype(int).reshape(3, n)
        movement = {}
        for reference, suffix in (("frozen", ""), ("joint", "_to_primary")):
            steps = np.asarray([a["first"+suffix] for a in entries])
            peak = np.asarray([a["peak"+suffix] for a in entries])
            check(np.array_equal(steps > 0, peak > 0) and all(
                0 <= time <= min(a["stop"], r["arms"][reference]["stop"])
                and (time>0) == (a["issued"] != r["arms"][reference]["issued"])
                for time, a, r in zip(steps, entries, ordered, strict=True)), "Unissued command counted")
            movement[reference] = dict(changed=int((steps>0).sum()), above=int((peak>1.e-4).sum()),
                                       second=int((steps>25).sum()))
        counts[k] = dict(success=int(y[k].sum()), by_weight=y[k].sum(1).tolist(), first=int(early[k].sum()),
                         steps=int(t.sum()), action=movement)
    diffs = {}
    for k in ARMS:
        row = paired.comparison(y["joint"], y[k], ids, spec["n"])
        diff = early["joint"]-early[k]
        row["early"] = dict(net=int(diff.sum()), saved=int((diff>0).sum()), lost=int((diff<0).sum()))
        changes = np.asarray([a["arms"][k]["first_to_primary"] for a in ordered])
        peak = np.asarray([a["arms"][k]["peak_to_primary"] for a in ordered])
        row["sensitivity"] = dev.statistics.flips_by_action(y["joint"]-y[k], changes.reshape(3,n), peak.reshape(3,n))
        diffs[k] = row
    return dict(counts=counts, comparisons=diffs,
                direction=paired.comparison(y["positive"], y["negative"], ids, spec["n"]))


def decision(scores: dict) -> dict:
    check(set(scores) == {"published", "novel"}, "Incomplete comparison")
    status = {}
    for name in ARMS:
        public, other = [scores[g]["comparisons"][name] for g in ("published", "novel")]
        status[name] = (public["net"]>0 and other["net"]>0 and min(other["halves"])>0
                        and min(other["effects"]["net"])>0 and other["effects"]["interval"][0]>0.)
    def family(names):
        return paired.paired.holm({g+"/"+k:s["comparisons"][k]["signs"]["p"]
                                   for g,s in scores.items() for k in names})
    def passed(names):
        return all(status[k] for k in names)
    combine = passed(("frozen", "backward", "contact", "joint_only"))
    order = passed(("reset", "swap", "last", "current"))
    structure = passed(("commuting", "sum", "gru", "fifo"))
    return dict(repeat=status, combined=combine, ordered=combine and order,
                structure=combine and order and structure, holm=family(run.dev.MAIN),
                extended=family(run.dev.MAIN+run.dev.EXTRA))


@torch.no_grad()
def audit(args) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    root = run.CACHE/"pilot" if args.pilot else run.OUT
    signatures = {k:sha(root/(k+".json")) for k in ("native", "world")}
    native, world = (run.common.submission(root, k, args.selection, args.pilot) for k in signatures)
    coeff = run.base.motion.inputs()["coefficients"]
    rows, summary, specs, checked = {}, {}, {}, set()
    with h5py.File(run.clips.SOURCE, "r", swmr=True) as f, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        current = None
        for b in run.batches(args.selection, args.pilot):
            if b.weight != current:
                gpu = run.panel.environment()["gpu"]
                book = run.armatures.study.records(gpu)
                params = {mode:run.armatures.study.parameters(b.weight, mode, book)[1]
                          for mode in run.armatures.cp.od.MODES}
                current = b.weight
            check(sha(b.record) == native[b.name], "Changed control")
            case = read(b.record)
            if b.group != "novel":
                for arm in run.WORLD:
                    tag = b.name+"/"+arm
                    check(sha(b.external(arm)) == world[tag], "Changed upstream record")
                    online.validate(b, read(b.external(arm)), arm, case)
                    checked.add(tag)
            data, info = cell(b, case, f, pool, params, coeff)
            summary[b.name] = info
            rows.setdefault(b.group, []).extend(data)
            specs[b.group] = b.spec
            print("Rebuilt joint repeat", b.name, flush=True)
            del b
    check(summary.keys() == native.keys() and checked == world.keys()
          and all(sha(root/(k+".json")) == v for k,v in signatures.items()), "Changed panel")
    if not args.pilot:
        detail = {k:score(v, specs[k]) for k,v in rows.items()}
        target = run.OUT/"outcomes.json"
        run.clips.save(target, dict(selection=args.selection, proofs=signatures, records=rows, summary=detail,
                                    decision=decision(detail), checks=summary), args.verify)
        if args.verify:
            run.clips.save(target.with_suffix(".verified.json"), dict(record=sha(target)), False)
    print("Verified joint repeat audits", len(summary), len(checked), flush=True)


if __name__ == "__main__":
    audit(run.common.options(True))
