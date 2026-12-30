"""Recompute the arrival diagnostic for commands executed before termination."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_delay_actions as actions
from analysis.mqr_jepa_intact_audit import check, read

exp = actions.exp
factual = actions.factual


def strict_view(data: dict, lag: int) -> dict:
    """Select t + lag < duration via the inclusive diagnostic's upper bound.

    For lag zero the active time mask already excludes t == duration. Do not
    shorten the zero-lag trace. Never change recorded physical durations.
    """
    if lag not in exp.LAGS:
        raise ValueError("Unknown lag")
    n = np.asarray(data["duration"], dtype=np.int64)
    if n.ndim != 1 or np.any((n < 1) | (n > exp.T)):
        raise ValueError("Expected positive trajectory lengths within the budget")
    return {**data, "duration": n - int(lag > 0)}


def record(seed: int, all_rows: dict) -> dict:
    base = factual.OUT/f"seed-{seed}.json"
    check(sha256(base.read_bytes()).hexdigest() == all_rows["source"]
          and read(base)["sources"] == factual.sources(seed), "Factual record changed")
    model = exp.first.live.options.frozen(seed, "jepa")
    arrays, meta = exp.first.low.starts.load(seed)
    ref = exp.policy.Reference.fit(model, exp.first.low.source_data(arrays))
    cells = {}
    audit = read(exp.OUT/f"audit-{seed}.json")["cells"]
    for panel in exp.BLOCKS:
        signs, _ = exp.first.committed(seed, panel, model)
        for lag in exp.LAGS:
            key = f"{panel}_{lag}"
            path = exp.OUT/f"cell-{seed}-{panel}-{lag}.json"
            check(audit[key]["receipt"] == sha256(path.read_bytes()).hexdigest(), "Cell changed")
            receipt = read(path)
            check(receipt["starts"] == meta["sha256"] and receipt["signs"] == exp.digest(signs)
                  and model.fingerprint() == receipt["model"], "Changed inputs")
            with np.load(exp.CACHE/f"{seed}-{panel}-{lag}-blind_jepa.npz", allow_pickle=False) as f:
                data = dict(f)
            check({k: exp.digest(v) for k, v in data.items()} ==
                  receipt["arms"]["blind_jepa"]["sha256"], "Changed rollout")
            strict = strict_view(data, lag)
            d = data["duration"].astype(np.int64)
            i, t = np.where(np.arange(exp.T)[None] + lag < d[:, None])
            ii, tt = actions.inputs(strict, signs, lag)[:2]
            check(np.array_equal(i, ii) and np.array_equal(t, tt), "Unexpected time indices")
            check(np.array_equal(data["applied"][i, t + lag], data["actions"][i, t]),
                  "Command did not reach actuator at predicted time")
            rows = actions.inspect(strict, signs, model, ref, lag)
            prior = all_rows["cells"][key]
            check(rows["all"]["n"] == len(t) and
                  prior["all"]["n"] - len(t) == (int((d >= lag).sum()) if lag else 0),
                  "Unexpected number of excluded observations")
            if not lag:
                check(rows == prior, "Zero-lag records changed")
            cells[key] = rows
    return dict(cells=cells)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = actions.OUT/"summary.json"
    summary = read(source)
    check(summary["source"] == sha256(Path(actions.__file__).read_bytes()).hexdigest(),
          "Parent script changed")
    records = {str(s): record(s, summary["inputs"][str(s)]) for s in exp.SEEDS}
    out = dict(scope="retrospective_actions_that_were_executed", inputs=records,
               means=actions.aggregate(records), parent=sha256(source.read_bytes()).hexdigest(),
               source=sha256(Path(__file__).read_bytes()).hexdigest())
    exp.first.low.write(actions.OUT/"strict.json", out, args.verify)
    for group in ("all", "object_static", "object_moved"):
        d = out["means"]["new"][group]
        print(group, d["n"], {k: v["squared_action_distance"] for k, v in d["values"].items()})


if __name__ == "__main__":
    main()
