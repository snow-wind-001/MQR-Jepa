"""Audit the number of distinct clip sources helped by recurrent forecasting."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_predictor_forecasts as scores
from analysis.mqr_jepa_intact_audit import TRAIN, check, read

parent, e1 = scores.run, scores.run.e1
ARMS = ("frozen", "multi_ring", "multi_ring_reset", "multi_linear", "multi_commuting",
        "single_ring", "multi_ring_swap", "multi_gru")
OUT = scores.clips.OUT/"origins.json"


def audit(verify: bool) -> None:
    _, _, design = parent.training()
    table, inventory = read(scores.OUTPUT), read(parent.OUT)
    check(inventory["sources"] == design["windows"][4480:] and inventory["code"] == parent.versions()
          and len(set(x[0] for x in inventory["sources"])) == 372
          and all(e1.sha256_file(ROOT/p) == v for p,v in table["inputs"].items()), "Changed sources")
    inputs = np.asarray(inventory["sources"])
    checks, totals = 0, {m: [] for m in ARMS}
    for w in TRAIN:
        group = table["weights"][str(w)]
        records = inventory["panels"][str(w)]
        target = scores.readback(w, "frozen", records)["projected"][:, 1:]
        raw = parent.fit.retrieve(parent.CACHE/f"{w}-scores.npz", group["rows"])
        for name in ARMS:
            plan = scores.readback(w, name, records)["roll"]
            # Explicit per-query distances, independent of dot-product retrieval.
            dist = np.stack([np.square(a[:, None]-b[None]).sum(2) for a,b in zip(plan, target, strict=True)])
            idx = np.arange(7)
            same = dist[:, idx, idx].copy()
            dist[:, idx, idx] = np.inf
            best = same+np.maximum(1.,same)*1.e-12 < dist.min(2)
            check(np.array_equal(best, raw[name+"__temporal"]) and
                  np.allclose(same/192., raw[name+"__mse"], rtol=1.e-13, atol=1.e-16),
                  "Different paired time or error")
            totals[name].append(same[:, 4]/192.)
            checks += best.size
    results = {}
    data = {name: np.stack(v).mean(0) for name,v in totals.items()}
    for name, row in data.items():
        if name == "multi_ring":
            continue
        delta = data["multi_ring"]-row
        logged = table["contrasts"]["multi_ring_minus_"+name]["mse5"]["mean"]
        check(abs(logged-delta.mean()) < 1.e-14, "Different paired mean")
        results[name] = dict(lower=int((delta < 0).sum()), higher=int((delta > 0).sum()),
                             median=float(np.median(delta)), mean=float(delta.mean()))
    meta = {p.name: e1.sha256_file(p) for p in (Path(__file__), scores.OUTPUT, parent.OUT)}
    scores.clips.save(OUT, dict(inputs=meta, sources=inputs.tolist(), rows={k:v.tolist() for k,v in data.items()},
                                time_queries=checks, contrasts=results), verify)
    print("Verified distinct origins", len(inputs), checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    audit(parser.parse_args().verify)
