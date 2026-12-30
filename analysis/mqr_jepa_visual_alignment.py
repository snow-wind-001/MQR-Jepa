"""Reconstruct the development-only visual calibration comparison by episode."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from analysis.mqr_jepa_real_pusht import VIEWS
from experiments.mqr_jepa_intact_eval import sha256_file, write_json
from mqr.jepa.alignment_objective import CONTROL_SPECS
from mqr.jepa.visual_alignment import TRAINABLE, CONTROLS

DEFAULT = ROOT/"analysis/results/mqr_jepa_v4/route_a"


def verify_cell(cell: dict, view: str, seed: int, second: bool) -> None:
    check(cell["view"] == view and cell["train_seed"] == seed and
          cell["scope"] == "real_recordings_development_only", "Wrong data or experiment")
    check(all(sha256_file(ROOT/p) == h for p,h in cell["sources"].items()), "Code drift")
    methods = set(CONTROL_SPECS if second else TRAINABLE)
    variants = methods if second else methods | set(CONTROLS)
    check(set(cell["geometry"]) == variants and len(cell["batches"]) == 16, "Incomplete streams")
    if not second:
        check(cell["fitting_episodes"] == list(range(16,80)), "Calibration prefix included in updates")
        check(cell["rotation_bytes"] == 192*192*8 and cell["scale"] > 0, "Invalid matrix record")
    for i, batch in enumerate(cell["batches"]):
        check(batch["episodes"] == list(range(16+4*i,20+4*i)) and batch["windows"] > 0,
              "Missing or out-of-order support episodes")
        check(set(batch["updates"]) == methods and all(len(v)==4 for v in batch["updates"].values()),
              "Unequal optimization budget")
        check(set(batch["committed_sha256"]) == variants | {"original"}
              and set(batch["after_sha256"]) == variants and set(batch["pre_update_mse"]) == variants | {"original"},
              "Prediction or update missing")
    for name, data in cell["geometry"].items():
        check(data["matrix_sha256"] == cell["batches"][-1]["after_sha256"][name], "Matrix changed")
        if name in ("normalized", "rotation", "summed", "reversed", "fixed_rotation"):
            check(max(data["orthogonality_error"], data["gram_relative_error"],
                      abs(data["energy_ratio"]-1)) < 1e-11, "Geometry lost")
        if name in ("bounded","fixed_bounded"):
            check(data["min_sv"] >= .8-1e-10 and data["max_sv"] <= 1.25+1e-10, "Spectral bound")
    ids = np.asarray(cell["scores"]["episode"])
    check(len(ids)==147 and np.array_equal(np.unique(ids),np.arange(80,104)), "Validation split")
    scores = cell["scores"]["methods"]
    expected = variants | {"original"}
    expected |= {"readout_"+k for k in expected}
    expected |= {"actual"} if second else {"actual","hold","support_mean"}
    check(set(scores) == expected, "Unexpected score panel")
    for method, data in scores.items():
        for metric, values in data["per_episode"].items():
            x = np.asarray(values)
            check(x.shape == (24,3) and np.isfinite(x).all() and np.min(x)>=0 and
                  np.allclose(x.mean(0), data[metric], rtol=1e-11, atol=1e-12), "Wrong aggregate")
            if metric == "retrieval":
                check(np.max(x)<=1, "Retrieval outside [0,1]")
    check(np.max(scores["actual"]["mse"]) == 0, "Nonzero actual error")


def summarize(rows: list[dict]) -> dict:
    check(all(set(r["geometry"]) == set(rows[0]["geometry"]) and set(r["scores"]) == set(rows[0]["scores"])
              for r in rows), "Unbalanced group")
    result = {}
    for k in sorted(rows[0]["scores"]):
        values = [r["scores"][k] for r in rows]
        entry = {}
        for metric in ("mse","retrieval"):
            data = np.mean([v["per_episode"][metric] for v in values], 0)
            entry[metric] = data.mean(0).tolist()
            entry["episode_"+metric] = data.tolist()
        if k in rows[0]["geometry"]:
            geom = [row["geometry"][k] for row in rows]
            entry["mean_geometry"] = {name: float(np.mean([g[name] for g in geom]))
                                      for name in geom[0] if not name.endswith("sha256")}
            entry["worst_gram_error"] = max(g["gram_relative_error"] for g in geom)
            entry["smallest_sv"] = min(g["min_sv"] for g in geom)
        result[k] = entry
    for k, entry in result.items():
        ref = "readout_rotation" if k.startswith("readout_") else "rotation"
        diff = np.subtract(entry["episode_mse"],result[ref]["episode_mse"])[:,2]
        entry["wins_over_rotation_25"] = int(np.sum(diff < 0))
        entry["losses_to_rotation_25"] = int(np.sum(diff > 0))
    return result


def collect(out: Path) -> dict:
    inputs, cells = {}, {}
    for view in VIEWS:
        cells[view] = []
        for seed in TRAIN:
            paths = [out/p/f"{view}-s{seed}.json" for p in ("visual_alignment", "alignment_controls")]
            a, b = map(read, paths)
            inputs.update({str(p.relative_to(out)):sha256_file(p) for p in paths})
            verify_cell(a, view, seed, False)
            verify_cell(b, view, seed, True)
            check(b["reference_sha256"] == sha256_file(paths[0]) and a["device"]==b["physical_gpu"],
                  "Different reference or device")
            for x,y in zip(a["batches"], b["batches"]):
                check(x["committed_sha256"]["original"] == y["committed_sha256"]["original"]
                      and x["windows"]==y["windows"], "Different frozen forecasts")
            m,n = (v["scores"]["methods"] for v in (a,b))
            for key in ("original","readout_original","actual"):
                check(m[key]==n[key], "Changed scoring window, reference, or readout")
            cells[view].append({"scores":{**m,**n}, "geometry":{**a["geometry"],**b["geometry"]}})
    return {"script":sha256_file(Path(__file__)), "inputs":inputs, "episodes":list(range(80,104)),
            "scope":"development only", "by_view":{k:summarize(v) for k,v in cells.items()},
            "equal_weight":summarize(sum(cells.values(),[]))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default=DEFAULT,type=Path)
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    report = collect(args.root)
    path = args.root/"visual_alignment_summary.json"
    if path.exists() or args.verify:
        check(read(path)==report, "Changed visual calibration result")
    else:
        write_json(path,report)
    print("24 development episodes, equal view and model weights")
    for k,v in report["equal_weight"].items():
        if k.startswith("readout_"):
            continue
        readout = report["equal_weight"].get("readout_"+k)
        print(k, np.round(v["mse"], 6), round(v["retrieval"][2], 4),
              round(readout["mse"][2],6) if readout else None)


if __name__ == "__main__":
    main()
