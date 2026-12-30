"""Replay spatial and reference policies and score only executed commands on paired origins."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Iterator

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_rgb_bn_control as shared
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_spatial_control as run

old, motion, replay = shared.earlier, shared.motion, shared.replay
SPECS, PRIMARY, BASE = run.SPECS, run.PRIMARY, run.BASE
MECHANISMS = (
    (PRIMARY+"_off", PRIMARY+"_hold"), ("spatial", "spatial_hold"),
    ("spatial_free_ring", "spatial_free"), ("cls_ring", "cls"),
    ("spatial", "cls"), ("spatial", "spatial_free"),
)


def audit_networks(w: int, books: tuple) -> Iterator[tuple]:
    """For holding, verify each nominal residual and disable the post-predictor write."""
    for name, model, net in run.networks(w, books):
        if name not in run.HOLDS:
            yield name, model, net
            continue
        check(SPECS[name].intervention == "off" and model.predict_residual, "Not holding")
        calls = []

        def observe(_, args, y):
            check(y.count_nonzero() == 0, "Holding predictor changed state")
            calls.append(len(y))

        handle = model.pred_proj.register_forward_hook(observe)
        try:
            yield name, model, net
            check(len(calls) >= 10 and len(calls) % 10 == 0, "Unverified nominal actions or hidden prediction")
        finally:
            handle.remove()


def causal(traces: dict, entries: dict) -> None:
    check(set(traces) == set(entries) == set(SPECS), "Partial spatial panel")
    for name, spec in SPECS.items():
        if name == spec.trained:
            continue
        active, base = traces[name], traces[spec.trained]
        blocks = {"swap": 3, "reset": 2, "current": 1, "off": 1}[spec.intervention]
        a, b = [entries[k]["receipt"]["calls"] for k in (name, spec.trained)]
        check(np.array_equal(active["first"][:, :blocks], base["first"][:, :blocks]) and
              np.array_equal(active["prefix"][:2+5*blocks], base["prefix"][:2+5*blocks]),
              "Intervention changed its own prefix")
        if len(a) == len(b) == 2 and np.array_equal(active["slots"], base["slots"]) and a[1]["inputs"] == b[1]["inputs"]:
            check(np.array_equal(active["second"][:, :blocks], base["second"][:, :blocks]),
                  "Intervention changed a matched replan before its first use")


def rows(weight: int, draw: int, starts: list, traces: dict, errors: dict) -> list:
    check(set(traces) == set(errors) == set(SPECS), "Missing policy")
    items = [dict(weight=weight, draw=draw, source=e, start=t, slot=i, arms={}, mechanisms={})
             for i, (e, t) in enumerate(starts)]
    for name, values in traces.items():
        first, peak, _ = replay.difference(values, traces[PRIMARY])
        own = SPECS[name].trained
        changed, relative, _ = replay.difference(values, traces[own])
        for i, row in enumerate(items):
            n = int(values["stops"][i])
            row["arms"][name] = dict(stop=n, success=int(values["success"][i]),
                final_error=errors[name][i].tolist(), issued=digest(values["sent"][i, :n]),
                first=int(first[i]), peak=float(peak[i]), own_first=int(changed[i]), own_peak=float(relative[i]))
    for left, right in MECHANISMS:
        first, peak, _ = replay.difference(traces[left], traces[right])
        for i, item in enumerate(items):
            item["mechanisms"][left+"_minus_"+right] = [int(first[i]), float(peak[i])]
    return items


def cost(name: str, count: int, replans: int) -> dict:
    spec = SPECS[name]
    if spec.trained in run.content.BASES:
        return old.budget(name, count, replans)
    recipe = run.fit.RECIPES[spec.trained]
    kind = recipe.memory
    if spec.intervention != "keep" and kind != "frozen":
        kind = "ring_"+spec.intervention
    value = motion.budget(kind, count, replans)
    # Three groups, a 64-wide dot product at 257 locations, then two spatial transforms.
    value["spatial_basis_bytes"] = (8*16+64)*4 if recipe.spatial else 0
    value["pooling_mac_per_image"] = 3*(257*64+8*16*16+8*8*16) if recipe.spatial else 0
    return value


def score(records: list) -> dict:
    order = sorted(records, key=lambda r: (r["weight"], r["draw"], r["slot"]))
    u = [(r["draw"], r["slot"], r["source"], r["start"]) for r in order]
    check(len(order) == 1800 and u == u[:600]*3 and len({v[2] for v in u}) == 600
          and [r["weight"] for r in order] == [w for w in TRAIN for _ in range(600)]
          and all(set(r["arms"]) == set(SPECS) for r in order), "Unpaired physical sources")

    def field(k, var):
        return np.array([r["arms"][k][var] for r in order]).reshape(3, -1)

    counts, pairs, ablate = {}, {}, {}
    success = {k: field(k, "success") for k in SPECS}
    sent = {k: field(k, "issued") for k in SPECS}
    for name, y in success.items():
        stop = field(name, "stop")
        t = int((stop > 25).sum())
        check(((stop > 0) & (stop <= 50)).all() and np.all((y == 1) | (stop == 50)), "Truncated episode")
        counts[name] = dict(success=int(y.sum()), weights=y.sum(1).tolist(),
            early=int(((stop <= 25) & (y == 1)).sum()), replan=t, steps=int(stop.sum()),
            cost=cost(name, len(order), t),
            final_error=np.mean([r["arms"][name]["final_error"] for r in order], axis=0).tolist())
        for prefix, methods, ref in (("", pairs, PRIMARY), ("own_", ablate, SPECS[name].trained)):
            first = field(name, prefix+"first")
            check(np.array_equal(first > 0, sent[name] != sent[ref]), "Execution mismatch")
            if ref != name:
                methods[name] = old.compare(success[ref]-y, first, field(name, prefix+"peak"))
    delta = success[PRIMARY] - success["spatial"] - success["spatial_free_ring"] + success["spatial_free"]
    separate = {}
    for left, right in MECHANISMS:
        label = left+"_minus_"+right
        first, peak = np.array([r["mechanisms"][label] for r in order]).T.reshape(2, 3, -1)
        check(np.array_equal(first > 0, sent[left] != sent[right]) and
              (right not in run.HOLDS or ((first == 0) | (first > 5)).all()), "Changed mechanism prefix")
        separate[label] = old.compare(success[left]-success[right], first.astype(int), peak)
    return dict(counts=counts, primary_minus=pairs, trained_minus=ablate, mechanisms=separate,
                anchor_memory=dict(net=int(delta.sum()), weights=delta.sum(1).tolist(), paired=replay.contrast(delta)))


@torch.inference_mode()
def audit(args) -> None:
    gpu = run.fit.old.bind()
    spec, table, history, books, stats = run.inputs(gpu)
    cache, out = run.folders(args.pilot)
    original = run.old.folders(False)[0]
    get = read if args.pilot else run.rgb.verified
    receipt = get(out/"receipts.json")
    check(receipt["design"] == run.sha(out/"design.json") and read(out/"design.json") == spec,
          "Changed spatial control")

    def consume(key, cell, draw, traces, errors):
        run.matched(cell, history[key])
        causal(traces, cell["arms"])
        for name in run.content.BASES:
            run.storage.retrieve(original/key/(name+".npz"), history[key]["arms"][name]["arrays"])
        return rows(cell["weight"], draw, cell["origins"], traces, errors)

    records, detail = shared.reconstruct(args, cache, receipt, table, stats, SPECS,
        lambda w: audit_networks(w, books), consume, "spatial controls")
    check(receipt == get(out/"receipts.json") and
          (spec, table, history, books) == run.inputs(gpu)[:4], "Changed study while verifying")
    if not args.pilot:
        scores = {panel: score(group) for panel, group in records.items()}
        tests = {panel+"/"+name: data["primary_minus"][name]["signs"]["p"]
                 for panel, data in scores.items() for name in run.MAIN}
        check(len(tests) == 8, "Wrong spatial test family")
        result = dict(receipt=run.sha(out/"receipts.json"), records=records, summary=scores,
                      holm=motion.paired.holm(tests), checks=detail)
        run.rgb.seal(out/"outcomes.json", result, args.verify)
    print("Verified spatial control replays", len(detail), len(SPECS), flush=True)


if __name__ == "__main__":
    audit(run.sample.launch(__doc__))
