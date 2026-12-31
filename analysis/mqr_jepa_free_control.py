"""Independent execution and ordered control checks for no-reference PushT weights."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Iterator

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_spatial_control as shared
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_free_control as run

RING, PLAIN, SPECS = run.RING, run.PLAIN, run.SPECS
PAIRS = run.TESTS + ((RING,PLAIN),)


def controlled(w: int, book: dict) -> Iterator[tuple]:
    for name,model,net in run.networks(w,book):
        if name not in run.HOLDS:
            yield name,model,net
            continue
        calls = []

        def zero(_, _args, output):
            check(not output.count_nonzero(), "Holding predicted an increment")
            calls.append(len(output))

        hook = model.pred_proj.register_forward_hook(zero)
        try:
            yield name,model,net
            check(len(calls)>=10 and len(calls)%10==0, "Missing prediction calls")
        finally:
            hook.remove()


def causal(traces: dict, entries: dict) -> None:
    check(set(traces)==set(entries)==set(SPECS), "Missing comparison")
    for name,spec in SPECS.items():
        if name==spec.trained:
            continue
        a,b = traces[name],traces[spec.trained]
        n = {"swap":3, "reset":2}.get(spec.intervention,1)
        check(np.array_equal(a["first"][:,:n],b["first"][:,:n])
              and np.array_equal(a["prefix"][:2+n*5],b["prefix"][:2+n*5]), "Premature motor change")
        aa,bb = [entries[k]["receipt"]["calls"] for k in (name,spec.trained)]
        if len(aa)==len(bb)==2 and np.array_equal(a["slots"],b["slots"]) and aa[1]["inputs"]==bb[1]["inputs"]:
            check(np.array_equal(a["second"][:,:n],b["second"][:,:n]), "Early matched replan effect")


def rows(cell: dict, draw: int, traces: dict, errors: dict) -> list:
    result = [dict(source=e,start=t,slot=i,draw=draw,weight=cell["weight"],arms={},effects={})
              for i,(e,t) in enumerate(cell["origins"])]
    for k,v in traces.items():
        for i,r in enumerate(result):
            n = int(v["stops"][i])
            r["arms"][k] = dict(success=int(v["success"][i]),stop=n,sent=digest(v["sent"][i,:n]),
                                  error=errors[k][i].tolist())
    for left,right in PAIRS:
        first,peak,_ = shared.replay.difference(traces[left],traces[right])
        for i,r in enumerate(result):
            r["effects"][left+"-"+right] = [int(first[i]),float(peak[i])]
    return result


def score(group: list) -> dict:
    order = sorted(group,key=lambda r:(r["weight"],r["draw"],r["slot"]))
    sources = [(r["draw"],r["slot"],r["source"],r["start"]) for r in order]
    check(len(order)==1800 and sources==sources[:600]*3 and len({r[2] for r in sources})==600
          and [r["weight"] for r in order]==[w for w in TRAIN for _ in range(600)]
          and all(set(r["arms"])==set(SPECS) for r in order), "Unpaired panel")
    counts, comparisons = {}, {}

    def field(k, name):
        return np.asarray([r["arms"][k][name] for r in order]).reshape(3,600)

    for k in SPECS:
        y, n = field(k,"success"),field(k,"stop")
        check(np.isin(y,[0,1]).all() and ((n>=1)&(n<=50)).all() and ((n==50)|(y==1)).all(),
              "Invalid native termination")
        counts[k] = dict(success=int(y.sum()),weights=y.sum(1).tolist(),steps=int(n.sum()),
                         early=int(((y==1)&(n<=25)).sum()),replans=int((n>25).sum()))
    for left,right in PAIRS:
        name = left+"-"+right
        diff = field(left,"success")-field(right,"success")
        first,peak = np.array([r["effects"][name] for r in order]).T.reshape(2,3,600)
        n = {"swap":3,"reset":2}.get(right, 0 if right==PLAIN else 1)
        check(np.array_equal(first>0,field(left,"sent")!=field(right,"sent"))
              and ((first==0)|(first>5*n)).all() and ((diff==0)|(first>0)).all(), "Bad effect timing")
        comparisons[name] = shared.old.compare(diff,first.astype(int),peak)
    return dict(counts=counts,comparisons=comparisons)


@torch.inference_mode()
def main(args) -> None:
    gpu = run.base.fit.old.bind()
    spec,table,previous,book,stats = run.inputs(gpu)
    cache,folder = run.folders(args.pilot)
    get = read if args.pilot else run.rgb.verified
    receipt = get(folder/"receipts.json")
    check(read(folder/"design.json")==spec and receipt["design"]==run.sha(folder/"design.json"),
          "Changed design")

    def consume(key,cell,draw,traces,errors):
        run.matched(cell,previous[key])
        causal(traces,cell["arms"])
        for name in (PLAIN,RING):
            run.storage.retrieve(run.base.folders(False)[0]/key/(name+".npz"),previous[key]["arms"][name]["arrays"])
        return rows(cell,draw,traces,errors)

    records, detail = shared.shared.reconstruct(args,cache,receipt,table,stats,SPECS,
        lambda w:controlled(w,book),consume,"no-reference controls")
    check((spec,table,previous,book)==run.inputs(gpu)[:4] and get(folder/"receipts.json")==receipt,
          "Input drift")
    if not args.pilot:
        pooled = {k:score(group) for k,group in records.items()}
        tests = {panel+"/"+left+"-"+right:d["comparisons"][left+"-"+right]["signs"]["p"]
                 for panel,d in pooled.items() for left,right in run.TESTS}
        check(len(tests)==12, "Partial contrast family")
        run.rgb.seal(folder/"outcomes.json",dict(records=records,summary=pooled,
                     holm=shared.motion.paired.holm(tests),checks=detail,
                     receipt=run.sha(folder/"receipts.json")),args.verify)
    print("Verified no-reference replays",len(detail),len(SPECS),flush=True)


if __name__=="__main__":
    main(run.base.sample.launch(__doc__))
