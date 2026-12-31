"""Isolate a single control before clipping, at training and prediction time."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_video_pairs as cross

vm, seal, video = cross.vm, cross.seal, cross.video


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        folder = video.source.CACHE / "last" / f"trial{pilot}"
        return folder, folder / "arrays"
    return video.source.OUT / "last", video.source.CACHE / "last"


def bind(pilot: int, gpu: str) -> tuple:
    source = 2 if pilot else 0
    root, cache = cross.paths(source)
    design, table, views, _ = cross.source(source, gpu)
    sub, audit = [signed(root/(name+".json")) for name in ("submitted","audit")]
    check(design==read(root/"design.json") and sub["design"]==sha(root/"design.json")
          and audit["submitted"]==sha(root/"submitted.json") and
          audit["rows"]==sha(root/"rows.json"),"Missing original paired controls")
    files = (Path(__file__), ROOT/"analysis/mqr_jepa_video_last.py",
             ROOT/"analysis/mqr_jepa_video_last_protocol.md", ROOT/"test_mqr_jepa_video_last.py")
    spec = dict(gpu=gpu,pilot=pilot,previous=sha(root/"audit.json"),
                files={str(p.relative_to(ROOT)):sha(p) for p in files})
    return spec, design, table, views, root, cache


def isolate(x: vm.Context, last: torch.Tensor, scale: vm.Scale) -> vm.Context:
    """Only the two specified values enter the normalization at each row."""
    if last.shape != (len(x.current), 2) or not torch.isfinite(last).all():
        raise ValueError("Expected one two-axis previous command per row")
    events = torch.zeros_like(x.events)
    events[:, 4, 8:10] = vm.scaled(last, scale.event[8:10])
    return vm.Context(x.current, events, torch.zeros_like(x.world), x.controls)


def prepare(data: dict, table: dict, cut: int, left: np.ndarray, right: np.ndarray) -> tuple:
    history, x, y, scale = cross.known(data, table, cut)
    last = history[1][:, 4, 8:10]
    observed = isolate(x,last,scale)
    # Deterministic row selection. World and event tensors are absent after isolation.
    h, u = [torch.from_numpy(v).cuda() for v in (left, right)]
    query = vm.Context(observed.current[h],observed.events[h],observed.world[h],observed.controls[u])
    return observed, y, query, scale


def main() -> None:
    a, gpu = video.options(),video.source.visual.setup()
    root, cache = paths(a.pilot)
    spec, cfg, table, views, _, _ = bind(a.pilot,gpu)
    seal(root/"design.json", spec, False)
    ids = table["starts"][:, 0]
    cut = video.batches(ids,a.pilot)[0][0]
    left, right = cross.pair.schedule(np.array(cfg["rows"]), np.array(cfg["order"]))
    batches = np.repeat(cfg["batch"], 16)
    records = {}
    for view, data in views.items():
        x, y, query, scale = prepare(data,table,cut,left,right)
        records[view] = {}
        for seed in cfg["seeds"]:
            save = cache/view/str(seed)
            receipt = cross.train_current(seed,ids,a.pilot,x,y,query,scale,batches,save,a.verify,
                                          previous=True)
            records[view][str(seed)] = dict(seed=seed,short=dict(previous=receipt))
            print("Submitted last command only",view,seed,flush=True)
    check(spec==bind(a.pilot,gpu)[0],"Changed reference")
    seal(root/"submitted.json",dict(design=sha(root/"design.json"),records=records),a.verify)


if __name__=="__main__":
    main()
