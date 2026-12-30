"""Extract three chromatic motion components from an existing, fixed source list."""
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
from experiments import mqr_jepa_innovation_clips as data
from experiments.mqr_jepa_intact_eval import sha256_file
from mqr.jepa import motion_regions as region

PROTOCOL = ROOT/"analysis/mqr_jepa_region_protocol.md"
OUT, CACHE = data.OUT/"regions", data.CACHE/"regions"


def versions() -> dict:
    from importlib.metadata import version

    import cv2
    files = (PROTOCOL, Path(__file__), Path(region.__file__), Path(data.__file__),
             ROOT/"test_mqr_jepa_region.py", ROOT/"analysis/mqr_jepa_region.py",
             data.OUT/"clips.json", data.OUT/"raw.json")
    return dict(files={str(p.relative_to(ROOT)):sha256_file(p) for p in files},
                numpy=np.__version__, opencv=cv2.__version__, scipy=version("scipy"))


def sources() -> tuple[dict, dict]:
    plan, rows = (read(data.OUT/name) for name in ("clips.json", "raw.json"))
    check(plan["collector"] == sha256_file(Path(data.__file__))
          and plan["protocol"] == sha256_file(data.PROTOCOL) and plan["splits"] == data.PARTS
          and rows["design"] == sha256_file(data.OUT/"clips.json")
          and set(rows["samples"]) == {k for k,_ in data.batches()}
          and len(set(e for e,_ in plan["windows"])) == sum(data.PARTS.values()), "Changed sources")
    return plan, rows["samples"]


def image_block(name: str, signature: str) -> np.ndarray:
    images = data.clips.load(data.CACHE/"pixels"/(name+".npy"), signature)
    check(images.dtype == np.uint8 and images.shape[1:] == (11,224,224,3), "Unexpected camera archive")
    return images


def calibration(plan: dict, samples: dict) -> dict:
    """Only fit-000 supplies palette and actuator association."""
    import cv2

    cv2.setNumThreads(1)
    row = samples["fit-000"]
    x = image_block("fit-000", row["pixels"])[:, [0,5,10]].copy()
    commands = data.clips.load(data.CACHE/"command"/"fit-000.npy", row["command"])
    mean, std = (np.asarray(plan["normalization"][k]) for k in ("mean", "std"))
    motion = (commands.reshape(64,2,25,2).astype(float)*std+mean).sum(2)
    colors = region.centers(x)
    engine = region.Segmenter(colors)
    observed = engine.sequence(x)
    result = region.assign(colors, observed, motion)
    a, b = result.order
    static, = set(range(3))-{a,b}
    order = [a, b, static]
    replaced = x[..., [2, 0, 1]]
    changed = engine.sequence(replaced)
    paired = region.Segmenter(colors[:, [2, 0, 1]]).sequence(replaced)
    check(np.array_equal(observed, paired), "Image and calibrated color change mismatch")
    return dict(**result.report(), indices=order, initial_rows=len(x),
                visible=observed[:, :, order, 7].mean((0,1)).tolist(),
                changed_visible=changed[:, :, order, 7].mean((0,1)).tolist())


def worker(args: tuple) -> tuple:
    import cv2

    cv2.setNumThreads(1)
    key, signature, palette, verify = args
    engine = region.Segmenter(palette)
    values = engine.sequence(image_block(key, signature))
    check(values.shape[1:] == (11,3,len(region.CHANNELS)) and np.isfinite(values).all(), "Invalid measurement")
    signature = data.clips.array(CACHE/(key+".npy"), values, verify)
    return key, signature, len(values)


def run(verify: bool, pilot: bool, workers: int) -> None:
    plan, samples = sources()
    source = versions()
    setup = calibration(plan, samples)
    colors = np.array(setup["colors"])[setup["indices"]]
    check(1 <= workers <= 8, "Invalid worker count")
    if pilot:
        print("Calibrated three components", setup, flush=True)
        return
    design = dict(source=source, calibration=setup)
    data.clips.save(OUT/"design.json", design, verify)
    work = [(key, samples[key]["pixels"], colors, verify) for key,_ in data.batches()]
    counts, values = 0, {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for key, signature, n in pool.map(worker, work):
            counts += n
            values[key] = signature
            print("Extracted regions", key, n, flush=True)
    check(counts == sum(data.PARTS.values()) and versions() == source and set(values) == set(samples),
          "Incomplete extraction")
    data.clips.save(OUT/"measurements.json", dict(design=sha256_file(OUT/"design.json"), samples=values), verify)
    print("Verified region extraction", counts, 11*counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.verify, args.pilot, args.workers)
