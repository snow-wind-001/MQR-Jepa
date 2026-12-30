"""Supplemental union-of-parts extraction on the exact first region panel."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_region as rgb
from mqr.jepa import region_masks

data, sha = rgb.data, rgb.sha256_file
OUT, CACHE = rgb.OUT/"union", rgb.CACHE/"union"
PROTOCOL = ROOT/"analysis/mqr_jepa_region_union_protocol.md"


def inputs() -> tuple:
    _, samples = rgb.sources()
    prior = read(rgb.OUT/"design.json")
    check(prior["source"] == rgb.versions(), "Different palette generating protocol")
    settings = prior["calibration"]
    colors = np.array(settings["colors"])[settings["indices"]]
    files = (PROTOCOL, Path(__file__), Path(region_masks.__file__), ROOT/"test_mqr_jepa_region_union.py",
             ROOT/"analysis/mqr_jepa_region_union.py", rgb.OUT/"design.json", rgb.OUT/"measurements.json")
    design = dict(colors=colors.tolist(), original=prior["source"],
                  code={str(p.relative_to(ROOT)):sha(p) for p in files})
    return design, samples


def worker(task: tuple) -> tuple:
    import cv2
    cv2.setNumThreads(1)
    key, signature, colors, verify = task
    engine = region_masks.Segmenter(colors)
    x = rgb.image_block(key, signature)
    observed = region_masks.extract(engine, x, "union")
    check(np.isfinite(observed).all() and observed.shape == (len(x),11,3,9), "Invalid components")
    return key, data.clips.array(CACHE/(key+".npy"), observed, verify)


def run(verify: bool, workers: int) -> None:
    design, samples = inputs()
    data.clips.save(OUT/"design.json", design, verify)
    jobs = [(k,s["pixels"],np.asarray(design["colors"]),verify) for k,s in sorted(samples.items())]
    check(1 <= workers <= 8, "Worker count exceeded")
    rows = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for k,v in pool.map(worker, jobs):
            rows[k] = v
            print("Extracted region unions", k, flush=True)
    check(inputs() == (design, samples) and set(samples) == set(rows), "Incomplete measurement")
    data.clips.save(OUT/"measurements.json", dict(source=sha(OUT/"design.json"), samples=rows), verify)
    print("Verified region unions", len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    run(args.verify, args.workers)
