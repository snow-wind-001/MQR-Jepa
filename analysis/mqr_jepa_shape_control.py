"""Reconstruct shape-conditioned predictions, action changes and native early stopping."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Iterator
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_protected_control as previous
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_shape_control as run

PRIMARY, SPECS, shared = run.PRIMARY, run.SPECS, previous.shared
sha, rgb, storage = run.sha, run.rgb, run.storage
MECHANISMS = (("bounded","bounded_hold"), (PRIMARY+"_off",PRIMARY+"_hold"),
              ("rotated_"+PRIMARY,"rotated_bounded"), ("bounded","rotated_bounded"))
OLD = dict(code_ring=PRIMARY, code="bounded", intact="intact")


def align_records(records: list, names: set) -> list:
    rows = sorted(records, key=lambda r:(r["weight"],r["draw"],r["slot"]))
    ids = [(r["draw"],r["slot"],r["source"],r["start"]) for r in rows]
    check(len(rows)==1800 and ids==ids[:600]*3 and len({r[2] for r in ids})==600 and
          all(set(r["arms"])==names for r in rows)
          and [v["weight"] for v in rows]==[w for w in TRAIN for _ in range(600)],
          "Incomplete or unmatched physical cells")
    return rows


def compare(rows: list, name: str, first: str = PRIMARY) -> dict:
    delta, offsets, peaks = [], [], []
    for record in rows:
        a,b = (record["arms"][key] for key in (first,name))
        step,peak = record["pairs"][first+"_minus_"+name]
        check((step>0)==(a["issued"]!=b["issued"]) and 0<=step<=min(a["stop"],b["stop"]),
              "Not the common executed history")
        delta.append(a["success"]-b["success"])
        offsets.append(step)
        peaks.append(peak)
    return previous.old.compare(*(np.array(x).reshape(3,600) for x in (delta,offsets,peaks)))


def score(records: list, spec: dict) -> dict:
    rows = align_records(records,set(SPECS))
    counts, y = {}, {}
    for name,arm in SPECS.items():
        a = [r["arms"][name] for r in rows]
        hits = y[name] = np.array([v["success"] for v in a]).reshape(3,600)
        stops = np.array([v["stop"] for v in a])
        n = int((stops>25).sum())
        group, key = run.MODELS[arm.trained]
        kind = run.training.recipes(group)[key].memory
        if kind!="frozen" and arm.intervention!="keep":
            kind = "ring_"+arm.intervention
        memory = previous.motion.budget(kind,len(rows),n)
        counts[name] = dict(success=int(hits.sum()), weights=hits.sum(1).tolist(),
                            early=int((stops<=25).sum()), steps=int(stops.sum()), replan=n,
                            encoder_bytes=spec["models"][group]["buffers"], memory=memory,
                            final_error=np.mean([v["final_error"] for v in a],axis=0).tolist())
    pairs = {a+"_minus_"+b:compare(rows,b,a) for a,b in
             [(PRIMARY,k) for k in SPECS if k!=PRIMARY]+list(MECHANISMS)}
    d = y[PRIMARY]-y["bounded"]-y["rotated_"+PRIMARY]+y["rotated_bounded"]
    return dict(counts=counts, pairs=pairs,
                interaction=dict(net=int(d.sum()), weights=d.sum(1).tolist(), paired=previous.replay.contrast(d)))


def networks(gpu: str, w: int, books: dict, keys: list, logs: dict, attempts: dict) -> Iterator[tuple]:
    check(not logs and not attempts, "Stale planning call")
    for label,model,net in run.networks(gpu,w,books):
        tape = []
        audit = attempts.setdefault(label,[]) if label in (PRIMARY,"bounded") else None
        yield label,model,previous.Capture(net,tape,label in run.HOLDS,audit)
        check(len(tape)>=len(keys), "Missing solve")
        logs[label] = tape


@torch.inference_mode()
def audit(args) -> None:
    gpu = run.fit.old.bind()
    spec,table,history,books,stats = run.inputs(gpu)
    cache,out = run.folders(args.pilot)
    get = read if args.pilot else rgb.verified
    receipt = get(out/"receipts.json")
    check(receipt["design"]==sha(out/"design.json") and read(out/"design.json")==spec,
          "Unrecognized shape control")
    groups = run.old.groups(table,args.pilot)
    tapes,causality,attempts,shadows = {},{},{},{}

    def consume(key, cell, draw, traces, errors):
        run.matched(cell,history[key])
        observed = previous.align(tapes,traces)
        causality[key] = previous.causal(traces,cell["arms"],observed)
        shadows[key] = previous.align_shadow(attempts,traces)
        if key==groups[cell["weight"]][-1]:
            check(not any(tapes.values()) and not any(attempts.values()), "Extra solve")
            tapes.clear()
            attempts.clear()
        return previous.rows(cell["weight"],draw,cell["origins"],traces,errors)

    with patch.multiple(previous, SPECS=SPECS, MECHANISMS=MECHANISMS):
        records, checks = shared.reconstruct(args,cache,receipt,table,stats,SPECS,
            lambda w:networks(gpu,w,books,groups[w],tapes,attempts),consume,"shape control")
    check(not tapes and not attempts and receipt==get(out/"receipts.json") and
          (spec,table,history,books)==run.inputs(gpu)[:4], "Changed deployment inputs")
    if not args.pilot:
        summaries = {p:score(rows,spec) for p,rows in records.items()}
        nonvisual = nulls(records,table)
        result = dict(receipt=sha(out/"receipts.json"),records=records,summary=summaries,null=nonvisual,
                      checks=checks,contributions=causality,shadow=shadows)
        rgb.seal(out/"outcomes.json",result,args.verify)
    print("Verified shape control replays", len(checks), len(SPECS), flush=True)


def nulls(records: dict, table: dict) -> dict:
    source = rgb.verified(run.control.NULLS)
    check(source["code"]==sha(Path(previous.null.__file__)) and
          source["source"]==sha(run.old.OUT/"outcomes.json"), "Wrong physical nulls")
    groups = {p:[] for p in records}
    for key,values in source["cells"].items():
        check(table[key]["weight"]==0, "Repeated nonvisual control")
        groups[table[key]["panel"]].extend(values)
    result = previous.null.report(groups,records)
    for group,rows in result.items():
        for key,entry in rows.items():
            check(entry["success"]==source["panels"][group][key]["success"], "Inertia mismatch")
    return result


def append_old(row: dict, name: str, old: dict, first: int, peak: float) -> None:
    check(all(old[k]==row[k] for k in ("source","start","slot","draw","weight")) and name in OLD,
          "Different original deployment")
    row["arms"][name] = old["arms"][OLD[name]]
    row["pairs"][PRIMARY+"_minus_"+name] = [int(first),float(peak)]


def evaluation_cells(table: dict) -> set[str]:
    """The registry also contains source draws. Require just the two development panels."""
    return {k for keys in run.old.groups(table,False).values() for k in keys}


def match_previous(verify: bool) -> None:
    """Only after both earlier and new panels pass, match by actual start and executed commands."""
    original_cache, original = run.control.folders(False)
    cache,out = run.folders(False)
    books, receipts = [], []
    for folder in (out,original):
        item = rgb.verified(folder/"outcomes.json")
        receipt = rgb.verified(folder/"receipts.json")
        check(item["receipt"]==sha(folder/"receipts.json") and receipt["design"]==sha(folder/"design.json"),
              "Changed signed controls")
        books.append(item)
        receipts.append(receipt)
    live, base = books
    current, earlier = (r["cells"] for r in receipts)
    table = run.sample.frames.groups()
    check(current.keys()==earlier.keys()==evaluation_cells(table), "Different starts")
    summaries, tests = {}, {}
    for panel, records in live["records"].items():
        rows = align_records(records,set(SPECS))
        key = lambda v:(v["weight"],v["draw"],v["slot"])
        lookup = {key(v):v for v in rows}
        prior = {key(v):v for v in base["records"][panel]}
        check(len(lookup)==len(prior)==1800 and lookup.keys()==prior.keys(), "Different physical grid")
        for tag, cell in current.items():
            if table[tag]["panel"]!=panel:
                continue
            entry = earlier[tag]
            run.matched(cell,entry)
            w,d = cell["weight"],table[tag]["draw"]
            a = storage.retrieve(cache/tag/(PRIMARY+".npz"), cell["arms"][PRIMARY]["arrays"])
            for name,ref in OLD.items():
                b = storage.retrieve(original_cache/tag/(ref+".npz"),entry["arms"][ref]["arrays"])
                low,peak,_ = previous.replay.difference(a,b)
                for i,(s,t) in enumerate(cell["origins"]):
                    k = (w,d,i)
                    row = lookup[k]
                    check((s,t)==(row["source"],row["start"]), "Changed trajectory")
                    append_old(row,name,prior[k],low[i],peak[i])
                    for arm,v in ((PRIMARY,a),(name,b)):
                        count = int(v["stops"][i])
                        record = row["arms"][arm]
                        check(record["issued"]==digest(v["sent"][i,:count]) and record["stop"]==count
                              and record["success"]==int(v["success"][i]), "Changed physical trial")
        align_records(rows,set(SPECS)|set(OLD))
        summary = live["summary"][panel]
        new = {name:compare(rows,name) for name in OLD}
        summaries[panel] = new
        for name in run.MAIN:
            if name=="last":
                p = live["null"][panel]["last"]["paired"][PRIMARY]["p"]
            else:
                pair = new[name] if name in OLD else summary["pairs"][PRIMARY+"_minus_"+name]
                p = pair["signs"]["p"]
            tests[panel+"/"+name] = p
    check(len(tests)==14, "Incomplete primary comparison family")
    rgb.seal(out/"paired.json", dict(earlier=sha(original/"outcomes.json"), now=sha(out/"outcomes.json"),
                                    comparisons=summaries, holm=previous.motion.paired.holm(tests)), verify)
    print("Verified paired physical shape comparisons", len(tests), flush=True)


if __name__ == "__main__":
    if "--compare" in sys.argv[1:]:
        check(sys.argv[1:] in (["--compare"], ["--verify","--compare"]), "Invalid comparison flags")
        match_previous("--verify" in sys.argv[1:])
    else:
        audit(run.sample.launch(__doc__))
