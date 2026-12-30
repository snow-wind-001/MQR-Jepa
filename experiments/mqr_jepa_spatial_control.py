"""Short-trained spatial INTACT policies in the original PushT episode and action protocol."""
from __future__ import annotations

import gc
from pathlib import Path
import sys
from typing import Iterator

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_rgb_bn_control as shared
from experiments import mqr_jepa_spatial_content as content

old, sample = shared.old, shared.motion
fit, rgb, storage, sha = content.fit, content.rgb, content.storage, content.sha
OUT, CACHE = fit.OUT/"control", fit.CACHE/"control"
PRIMARY, BASE = fit.PRIMARY, old.BASE
HOLDS = {key+"_hold": key for key in ("spatial", PRIMARY)}
MAIN = (BASE, "spatial", "spatial_gru", "spatial_instant")
SPECS = {**{k: old.Variant(k) for k in (*content.BASES, *fit.RECIPES)},
         **{PRIMARY+"_"+k: old.Variant(PRIMARY, k) for k in rgb.MEMORY},
         **{k: old.Variant(value, "off") for k, value in HOLDS.items()}}


def folders(pilot: bool) -> tuple:
    return (CACHE/"pilot", CACHE/"pilot") if pilot else (CACHE/"native", OUT)


def design(gpu: str, table: dict, plan: dict) -> dict:
    files = [Path(__file__), Path(shared.__file__), Path(content.__file__), fit.OUT/"checks.json",
             old.OUT/"receipts.json", old.OUT/"outcomes.json", ROOT/"analysis/mqr_jepa_rgb_bn_control.py",
             ROOT/"analysis/mqr_jepa_spatial_control.py", ROOT/"analysis/mqr_jepa_spatial_control_protocol.md",
             ROOT/"test_mqr_jepa_spatial_control.py"]
    check(read(old.OUT/"design.json") == old.design(gpu, table, plan) and
          sha(old.OUT/"design.json") == shared.REFERENCE, "Changed assessment conditions")
    return dict(original=shared.REFERENCE, fits=sha(fit.OUT/"design.json"), primary=PRIMARY, main=list(MAIN),
                network={k: [v.trained, v.intervention, k in HOLDS] for k, v in SPECS.items()}, step=128,
                code={str(p.relative_to(ROOT)): sha(p) for p in files}, device=gpu)


def inputs(gpu: str) -> tuple:
    plan, _ = rgb.registered(gpu)
    table = sample.frames.groups()
    history = shared.previous()
    books = rgb.trained(gpu), content.trained(gpu)
    return design(gpu, table, plan), table, history, books, old.scale_stats(plan["normalization"])


def preserve(model: torch.nn.Module) -> None:
    """Freeze the nominal representation at every step. Used only on fresh diagnostic copies."""
    check(model.predict_residual and not model.training and all(not p.requires_grad for p in model.parameters()),
          "Need the frozen spatial predictor")
    head = model.pred_proj.net[-1]
    check(isinstance(head, torch.nn.Linear) and head.out_features == 192, "Changed end of predictor")
    head.weight.zero_()
    head.bias.zero_()


def networks(w: int, books: tuple) -> Iterator[tuple]:
    original, spatial = books
    for trained in (*content.BASES, *fit.RECIPES):
        if trained in content.BASES:
            model, net, _ = fit.old.restore(w, trained, 128, original, fit.DEVICE)
        else:
            model, net, _ = fit.restore(w, trained, 128, spatial)
        before = [storage.hashes(m) for m in (model, net)]
        for name, spec in SPECS.items():
            if spec.trained == trained and name not in HOLDS:
                yield name, model, net
                check(before == [storage.hashes(m) for m in (model, net)], "Updated frozen policy")
        del model, net
        if trained+"_hold" in HOLDS:
            model, net, _ = fit.restore(w, trained, 128, spatial)
            preserve(model)
            frozen = [storage.hashes(m) for m in (model, net)]
            yield trained+"_hold", model, net
            check(frozen == [storage.hashes(m) for m in (model, net)], "Updated holding policy")
            del model, net
        gc.collect()
        torch.cuda.empty_cache()


def matched(cell: dict, previous: dict) -> None:
    check(cell["origins"] == previous["origins"] and cell["weight"] == previous["weight"]
          and set(cell["arms"]) == set(SPECS), "Unpaired control data")
    for k in content.BASES:
        check(cell["arms"][k] == previous["arms"][k], "Unreproduced original network")
    start = cell["arms"][BASE]["receipt"]["calls"][0]
    for item in cell["arms"].values():
        first = item["receipt"]["calls"][0]
        check(all(first[k] == start[k] for k in ("inputs", "preceding", "rgb", "goal", "calls")),
              "Changed actor context or solver budget")


@torch.inference_mode()
def collect(args) -> None:
    gpu = fit.old.bind()
    spec, table, history, books, stats = inputs(gpu)
    cache, out = folders(args.pilot)
    rgb.clips.save(out/"design.json", spec, args.verify)
    print("Locked spatial control", sha(out/"design.json"), flush=True)
    cells = shared.execute(args, cache, table, stats, SPECS, lambda w: networks(w, books), "spatial control")
    for k, cell in cells.items():
        matched(cell, history[k])
    check((spec, table, history, books) == inputs(gpu)[:4], "Changed control sources")
    save = rgb.clips.save if args.pilot else rgb.seal
    save(out/"receipts.json", dict(design=sha(out/"design.json"), cells=cells), args.verify)
    print("Verified spatial control", len(cells), len(SPECS), flush=True)


if __name__ == "__main__":
    collect(sample.launch(__doc__))
