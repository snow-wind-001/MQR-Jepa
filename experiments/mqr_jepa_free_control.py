"""Run matched post-training interventions on the two no-reference PushT policies."""
from __future__ import annotations

import gc
from pathlib import Path
import sys
from typing import Iterator

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_spatial_control as base

rgb, storage, sha = base.rgb, base.storage, base.sha
OUT, CACHE = base.fit.OUT/"free_control", base.fit.CACHE/"free_control"
PLAIN, RING = "spatial_free", "spatial_free_ring"
SPECS = {PLAIN:base.old.Variant(PLAIN), RING:base.old.Variant(RING),
         **{k:base.old.Variant(RING, k) for k in ("current","off","reset","swap")},
         "hold":base.old.Variant(RING, "off"), "plain_hold":base.old.Variant(PLAIN, "off")}
HOLDS = ("hold", "plain_hold")
TESTS = tuple((RING,k) for k in ("current","off","reset","swap")) + (
    ("off","hold"), (PLAIN,"plain_hold"))


def folders(pilot: bool) -> tuple[Path,Path]:
    return (CACHE/"pilot", CACHE/"pilot") if pilot else (CACHE/"native",OUT)


def inputs(gpu: str) -> tuple:
    spec, table, _, books, stats = base.inputs(gpu)
    folder = base.OUT
    history = rgb.verified(folder/"receipts.json")
    scores = rgb.verified(folder/"outcomes.json")
    paths = (Path(__file__), ROOT/"analysis/mqr_jepa_free_control.py", ROOT/"test_mqr_jepa_free_control.py",
             ROOT/"analysis/mqr_jepa_free_control_protocol.md", folder/"outcomes.json", folder/"receipts.json")
    check(spec==read(folder/"design.json") and history["design"]==sha(folder/"design.json")
          and scores["receipt"]==sha(folder/"receipts.json"), "Unknown base control")
    metadata = dict(code={str(p.relative_to(ROOT)):sha(p) for p in paths}, gpu=gpu, prior=history["design"],
                    specs={k:[v.trained,v.intervention,k in HOLDS] for k,v in SPECS.items()})
    return metadata, table, history["cells"], books[1], stats


def networks(weight: int, book: dict) -> Iterator[tuple]:
    for trained in (PLAIN,RING):
        for holding in (False,True):
            model, net, _ = base.fit.restore(weight, trained, 128, book)
            if holding:
                base.preserve(model)
            before = [storage.hashes(m) for m in (model,net)]
            for name,spec in SPECS.items():
                if spec.trained==trained and (name in HOLDS)==holding:
                    yield name,model,net
                    check(before==[storage.hashes(m) for m in (model,net)], "Changed evaluation weights")
            del model, net
            gc.collect()
            torch.cuda.empty_cache()


def matched(cell: dict, previous: dict) -> None:
    check(cell["weight"]==previous["weight"] and cell["origins"]==previous["origins"]
          and set(cell["arms"])==set(SPECS), "Mismatched panel")
    for key in (PLAIN,RING):
        check(cell["arms"][key]==previous["arms"][key], "Different unmodified model execution")
    ref = cell["arms"][RING]["receipt"]["calls"][0]
    for v in cell["arms"].values():
        first = v["receipt"]["calls"][0]
        check(all(ref[k]==first[k] for k in ("inputs","rgb","goal","preceding","calls")),
              "Changed camera, context, or budget")


@torch.inference_mode()
def collect(args) -> None:
    gpu = base.fit.old.bind()
    spec, table, previous, book, stats = inputs(gpu)
    cache, folder = folders(args.pilot)
    rgb.clips.save(folder/"design.json", spec, args.verify)
    cells = base.shared.execute(args, cache, table, stats, SPECS, lambda w: networks(w,book), "free controls")
    for key,cell in cells.items():
        matched(cell,previous[key])
    check((spec,table,previous,book)==inputs(gpu)[:4], "Source drift")
    save = rgb.clips.save if args.pilot else rgb.seal
    save(folder/"receipts.json", dict(design=sha(folder/"design.json"),cells=cells), args.verify)
    print("Verified no-reference interventions",len(cells),len(SPECS),flush=True)


if __name__ == "__main__":
    collect(base.sample.launch(__doc__))
