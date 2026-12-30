"""Join G2 winning costs to the correct simulator slots, after protocol scoring."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments.mqr_jepa_intact_eval import DEFAULT_HOME, sha256_file
from experiments.mqr_jepa_pusht_arrivals import DEV, save

G2 = DEV/"pusht-guarded-feedback"
PREFIX = DEV/"pusht-guarded-prefix"
KEY = "8baeefa5c00f38a7c10dbea1b2d2bdc1d96dfe68deb4381e7bb7861cc125adfd"


def trace_costs(report: dict, stream: str) -> list[dict]:
    """Establish the slot permutation from both the prefix and the actual searches."""
    rows = report["records"][stream]
    table = {(r["weight"], r["draw"], r["slot"]): r for r in rows if r["live"]}
    check(len(table) == sum(r["live"] for r in rows) == 284, "Missing survivor or duplicate")
    records = []
    for w, d in sorted({t[:2] for t in table}):
        file = PREFIX/f"dev-pusht-s{w}-e{d}-baseline.json"
        ref = read(file)
        slots = ref["trace"]["solver_calls"][1]["slots"]
        with np.load(DEFAULT_HOME/ref["cache"], allow_pickle=False) as data:
            check(data["live"].tolist() == slots and slots == sorted(s for a, b, s in table if (a,b) == (w,d)),
                  "Prefix or survivor order changed")
        audits = {}
        for m in ("plain", "feedback_ring", "endpoint", "duplicate", "key_swap", "feedback_swap",
                  "feedback_sum", "feedback_endpoint", "wrong_feedback", "reference_feedback"):
            label = f"w{w}-d{d}-{stream}-{m}"
            branch = G2/(label+".json")
            item = read(branch)
            info = report["audit"][label]
            check(item["prefix"] == sha256_file(file) and sha256_file(branch) == info["file"]
                  and item["selection_id"] == KEY and item["selection"]["slots"] == slots
                  and len(info["checks"]) == len(slots), "Unlinked or reordered candidate set")
            audits[m] = info["checks"]
        for i, slot in enumerate(slots):
            row = table[w, d, slot]
            outcomes = row["outcomes"]
            check(row["start"] == ref["starts"][slot]
                  and outcomes["duplicate"]["issued"] == outcomes["endpoint"]["issued"], "Wrong binding")
            primary = audits["feedback_ring"][i]
            costs = {m: v[i]["winning_cost"] for m, v in audits.items()}
            status = {m: outcomes[m]["success"] for m in audits}
            error = {m: v[i]["common"]["beta_mae_to_ring"] for m, v in audits.items()
                     if v[i].get("common")}
            records.append(dict(weight=w, draw=d, slot=slot, start=row["start"], success=status, costs=costs,
                                error=error, common=primary["common"], bytes=primary["stats_bytes"]))
    return records


def counts(records: list[dict]) -> dict:
    delta = np.array([r["success"]["feedback_ring"]-r["success"]["plain"] for r in records])
    change = np.array([r["costs"]["feedback_ring"]-r["costs"]["plain"] for r in records])
    check(np.isfinite(change).all(), "Nonfinite cost")
    split = {}
    for key, selected in (("lower", change < 0.), ("same", change == 0.), ("higher", change > 0.)):
        split[key] = dict(n=int(selected.sum()), rescued=int((delta[selected] > 0).sum()),
                          harmed=int((delta[selected] < 0).sum()))
    means = {m: float(np.mean([r["error"][m] for r in records])) for m in records[0]["error"]}
    beta = {k: float(np.mean([r["common"][k] for r in records])) for k in
            ("beta_mean", "beta_sd", "relative_to_reference_rms")}
    return dict(groups=split, mean_beta_error=means, beta=beta,
                regression_bytes=sorted(set(r["bytes"] for r in records)))


def analyze() -> dict:
    parent = G2/"summary.json"
    r = read(parent)
    check(r["selection"] == KEY and sha256_file(G2/"design.json") == KEY and len(r["audit"]) == 540,
          "Only the completed G2 development study")
    records = {k: trace_costs(r, k) for k in ("original", "repeat")}
    paired = list(zip(records["original"], records["repeat"], strict=True))
    check(all(all(a[k] == b[k] for k in ("start", "weight", "draw", "slot")) for a, b in paired),
          "Noise stream pairing changed")
    delta = np.array([[q["success"]["feedback_ring"]-q["success"]["plain"] for q in p] for p in paired])
    return dict(scope="post_hoc_g2_development", parent=sha256_file(parent), code=sha256_file(Path(__file__)),
                records=records, totals={k: counts(v) for k, v in records.items()},
                shared_rescues=int((delta == 1).all(1).sum()), shared_harms=int((delta == -1).all(1).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    data = analyze()
    save(G2/"winning_costs.json", data, parser.parse_args().verify)
    print(data["totals"], data["shared_rescues"], data["shared_harms"])
