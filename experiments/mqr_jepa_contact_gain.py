"""Submit second-leg PushT translations without opening the later measurement records."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import signed
from experiments import mqr_jepa_contact_feedback as parent
from experiments.mqr_jepa_hidden_velocity import seal
from mqr.jepa import contact_gain as model

sha = parent.sha
OUT, CACHE = parent.OUT / "gain", parent.CACHE / "gain"
NAMES = ("gain", "frozen", "additive", "shuffled", "constant")
PANELS = ("validation", "replication")


def inputs() -> tuple[dict, dict, dict]:
    receipt = signed(parent.OUT / "receipts.json")
    # Only bind the archived scoring source here, never open its arrays or outcomes.
    scores = parent.OUT / "outcomes.verified.json"
    cfg = read(parent.OUT / "design.json")
    check(receipt["design"] == sha(parent.OUT / "design.json")
          and all(sha(ROOT / k) == v for k,v in cfg["code"].items())
          and cfg["primary"] == "feedback", "Changed contact observations or model")
    grid = parent.selected(0)
    check(receipt["cells"].keys() == grid.keys(), "Different archive selection")
    code = [Path(__file__), Path(model.__file__), ROOT / "test_mqr_jepa_contact_gain.py",
            ROOT / "analysis/mqr_jepa_contact_gain.py", ROOT / "analysis/mqr_jepa_contact_gain_protocol.md"]
    spec = dict(receipt=sha(parent.OUT / "receipts.json"), later=read(scores)["record"],
                names=list(NAMES), seed=445931, draws=10000, code={str(p.relative_to(ROOT)):sha(p) for p in code})
    return spec, receipt, grid


def read_visible(key: str, stamp: str) -> dict:
    """Read the two image descriptors, issued-prefix forecast and the L trajectory forecasts."""
    old, initial, first, _, _ = parent.receipt(key)
    path = parent.OUT / "cells" / (key+".json")
    check(sha(path) == stamp, "Changed first or second forecasts")
    cell = read(path)
    after = old["prefixes"]["joint"]["after"]
    arrival = parent.public_fields(parent.joint.CACHE / "native" / key / "after_joint.npz", after,
                                   ("cls_late", "slots"))
    ix = arrival["slots"]
    _, cache = parent.roots(0)
    left = parent.public_fields(cache / key / "first.npz", cell["first"], ("feedback_forecast", "issued"))
    right = parent.public_fields(cache / key / "second.npz", cell["second"],
        ("frozen_predicted", "feedback_predicted", "feedback_available", "frozen_available", "late"))
    check(cell["origins"] == old["origins"] and np.array_equal(left["issued"], first)
          and cell["arms"]["late"] == old["arms"]["joint"]
          and np.array_equal(right["frozen_available"], right["feedback_available"])
          and np.all(np.diff(ix)>0) and (ix>=0).all() and (ix<100).all(), "Different L support")
    return dict(slots=ix, anchors=np.asarray(old["origins"])[ix], before=initial["cls_late"][ix],
                after=arrival["cls_late"], p=left["feedback_forecast"][ix], q=right["frozen_predicted"],
                additive=right["feedback_predicted"], available=right["feedback_available"], late=right["late"],
                issued=first[ix])


def local(x: dict) -> tuple:
    a,b = (torch.as_tensor(x[k]) for k in ("before", "after"))
    y, visible = parent.fb.od.target(a, b[:,None])
    valid = visible[:,0] & parent.fb.od.observed(b) & torch.as_tensor(x["available"])
    p = torch.as_tensor(x["p"][:, :2])
    return p, y[:,0,:2], valid & (p.square().sum(1)>0)


def select(grid: dict, key: str) -> list:
    """A fixed comparison coefficient sees only the other panel's past, with the same weights."""
    origin = grid[key]
    return sorted(k for k,b in grid.items() if b["weight"] == origin["weight"] and b["panel"] != origin["panel"])


@torch.no_grad()
def propose(batch: tuple, reference: list, x: dict) -> dict:
    gain = model.fit(*batch)
    valid = batch[2]
    wrong = torch.ones_like(gain)
    if valid.sum() > 1:
        wrong[valid] = torch.roll(gain[valid], 1)
    other = tuple(torch.cat(items) for items in zip(*reference, strict=True))
    constant = torch.where(valid, model.fit(*other, pooled=True), 1.)
    q = torch.as_tensor(x["q"])
    predictions = torch.stack((model.apply_gain(q, gain), q, torch.as_tensor(x["additive"]),
                               model.apply_gain(q, wrong), model.apply_gain(q, constant)), 1)
    return dict(gain=gain.numpy(), valid=valid.numpy(), constant=constant.numpy(),
                wrong=wrong.numpy(), predictions=predictions.numpy())


def submit(verify: bool) -> None:
    spec, receipts, grid = inputs()
    seal(OUT / "design.json", spec, False)
    info = {k:read_visible(k,h) for k,h in receipts["cells"].items()}
    observations = {k:local(x) for k,x in info.items()}
    cells = {}
    for k,x in info.items():
        others = select(grid,k)
        check(len(others)==6, "Wrong number of comparison batches")
        fields = propose(observations[k], [observations[j] for j in others], x)
        cells[k] = dict(sources=others, inputs={n:digest(t) for n,t in x.items()},
                        outputs=parent.fit.retain(CACHE/(k+".npz"), fields, verify))
    seal(OUT / "submitted.json", dict(cells=cells, design=sha(OUT/"design.json")), verify)
    print("Verified sealed gain forecasts", len(cells), flush=True)


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    submit(options().verify)
