"""Recompute original test and local-only strata from the existing 32 real episodes."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_real_origins as origins
from analysis import mqr_jepa_real_pusht as prior
from analysis.mqr_jepa_intact_audit import check, read
from experiments.mqr_jepa_intact_eval import sha256_file
from experiments.mqr_jepa_pusht_arrivals import save

BASE = origins.real.DEFAULT_RESULTS
OUTPUT = BASE/"original_split_results.json"


def score(item: dict, ids: list[int], group: list[int]) -> dict:
    mask = np.isin(ids, group)
    check(sum(mask) == len(group), "Unknown original episode")
    result = {}
    for name in (prior.PRIMARY, *prior.CONTROLS, "actual"):
        result[name] = {}
        for metric in prior.METRICS:
            x = np.array(item[name]["per_episode"][metric])
            check(x.shape == (32, 3) and np.allclose(x.mean(0), item[name][metric]), "Subgroup drift")
            result[name][metric] = x[mask].mean(0).tolist()
    return result


def report() -> dict:
    src, path = read(origins.OUTPUT), BASE/"test.json"
    logged = read(path)
    check(src["code"] == sha256_file(Path(origins.__file__)) and logged["sources"] == prior.sources()
          and logged["selection"] == sha256_file(BASE/"selection.json"), "Old inputs not verified")
    groups = {k: v["test"] for k, v in src["groups"].items()}
    ids = logged["episodes"]
    check(sorted(groups["test"]+groups["train"]) == ids and len(groups["test"]) == 14,
          "Unmatched local vs original splits")
    raw = logged["records"]
    average = prior.average([v["methods"] for v in raw.values()])
    for name, row in average.items():
        for metric in prior.METRICS:
            check(np.allclose(row["per_episode"][metric], logged["macro"][name]["per_episode"][metric],
                              rtol=0., atol=1.e-12), "Wrong order or repetitions")
    scores = {}
    for group, episodes in groups.items():
        sub = score(average, ids, episodes)
        per_view = {}
        for v in prior.VIEWS:
            entries = [record["methods"] for key, record in raw.items() if key.startswith(v+"-s")]
            check(len(entries) == 3, "Missing weight")
            per_view[v] = score(prior.average(entries), ids, episodes)
        mask = np.isin(ids, episodes)
        ref = np.array(average["image_jepa_command"]["per_episode"]["mse"])[mask, -1]
        main = np.array(average[prior.PRIMARY]["per_episode"]["mse"])[mask, -1]
        delta = ref-main
        indices = np.random.default_rng(50391).integers(len(episodes), size=(10000, len(episodes)))
        scores[group] = dict(episodes=episodes, macro=sub, views=per_view,
                             windows=int(np.isin(next(iter(raw.values()))["episode"], episodes).sum()),
                             paired=dict(mse_gain=delta.tolist(), lower_episodes=int((delta > 0).sum()),
                                         ci95=np.quantile(delta[indices].mean(1), [.025, .975]).tolist()))
    return dict(scope="subgroups_of_previously_scored_local_holdout", results=scores,
                code=sha256_file(Path(__file__)), source=sha256_file(origins.OUTPUT), parent=sha256_file(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    save(OUTPUT, report(), p.parse_args().verify)
    print("Checked original real test subset")
