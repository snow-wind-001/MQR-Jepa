"""Pack spatial supervision separately from feature extraction and model deployment."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_patch_tokens as stream
from experiments import mqr_jepa_region_union as union
from mqr.jepa import region_masks as masks

data, clips, rp, sha = stream.data, stream.clips, stream.rp, union.sha
OUT, CACHE = stream.OUT/"teacher.json", stream.CACHE/"teacher"
RULES = ("single", "union")


def sources() -> tuple:
    setup, rows = union.inputs()
    files = (Path(__file__), Path(stream.__file__), Path(rp.__file__), stream.PROTOCOL,
             ROOT/"analysis/mqr_jepa_patch_teacher.py", ROOT/"test_mqr_jepa_patch_teacher.py")
    spec = dict(measurement=setup, rules=list(RULES), sizes=stream.SETTINGS,
                code={str(p.relative_to(ROOT)):sha(p) for p in files})
    return spec, rows


def pack(images: np.ndarray) -> np.ndarray:
    """[N,2,224,224] boolean -> [N,256,49] bytes for independent patch sampling."""
    check(images.dtype == np.bool_ and images.ndim == 4 and images.shape[1:] == (2,224,224),
          "Invalid targets")
    bits = rp.patchify(torch.from_numpy(images))
    check(torch.equal(rp.fold(bits),torch.from_numpy(images)), "Mask and pixel axes differ")
    return np.packbits(bits.numpy(), axis=-1, bitorder="little")


def unpack(blocks: np.ndarray) -> np.ndarray:
    check(blocks.dtype == np.uint8 and blocks.ndim >= 2 and blocks.shape[-1] == 49,
          "Unexpected packed input")
    return np.unpackbits(blocks, axis=-1, bitorder="little")


def path(key: str, rule: str) -> Path:
    return CACHE/rule/(key+".npy")


def run(verify: bool) -> None:
    import cv2
    cv2.setNumThreads(1)
    spec, inputs = sources()
    engine = masks.Segmenter(np.array(spec["measurement"]["colors"][:2]))
    report = dict(design=spec, samples={})
    for part in stream.SETTINGS:
        n = 0
        for key in stream.keys(part):
            x = union.rgb.image_block(key, inputs[key]["pixels"])
            n += len(x)
            record = report["samples"][key] = {}
            for rule in RULES:
                blocks = []
                for row in x:
                    labels = np.stack([masks.teacher(engine,image,rule) for image in row])
                    blocks.append(pack(labels))
                compact = np.stack(blocks)
                check(compact.shape == (len(x),11,256,49), "Incomplete supervision")
                record[rule] = clips.array(path(key,rule),compact,verify)
            print("Extracted paired masks", key, flush=True)
        check(n == stream.SETTINGS[part], "Changed source size")
    check(sources() == (spec,inputs), "Source changed")
    clips.save(OUT, report, verify)
    print("Verified paired masks", len(report["samples"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    run(cli.parse_args().verify)
