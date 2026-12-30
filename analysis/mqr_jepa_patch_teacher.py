"""Check teacher pixel correspondence and visibility before training any mask decoder."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_region_union as alt
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_patch_teacher as study

stream, clips, sha = study.stream, study.clips, study.sha
OUT = stream.OUT/"teacher_audit.json"


def decode(block: np.ndarray) -> np.ndarray:
    check(block.shape[-2:] == (256,49) and block.dtype == np.uint8, "Wrong label packing")
    shifts = (block[..., None] >> np.arange(8,dtype=np.uint8)) & 1
    grid = shifts.reshape(-1,16,16,2,14,14)
    return grid.transpose(0,3,1,4,2,5).reshape(*block.shape[:-2],2,224,224).astype(bool)


def audit(verify: bool) -> None:
    spec, inputs = study.sources()
    record = read(study.OUT)
    check(record["design"] == spec and set(record["samples"]) ==
          {k for part in stream.SETTINGS for k in stream.keys(part)}, "Different source list")
    colors = np.array(spec["measurement"]["colors"][:2])
    coverage = {}
    for name, size in stream.SETTINGS.items():
        counts = {rule:np.zeros((2,2),dtype=np.int64) for rule in study.RULES}
        for key in stream.keys(name):
            x = study.union.rgb.image_block(key, inputs[key]["pixels"])
            for rule in study.RULES:
                packed = clips.load(study.path(key,rule),record["samples"][key][rule])
                for i, row in enumerate(x):
                    original = np.stack([alt.visual(frame,colors,rule) for frame in row])
                    check(np.array_equal(decode(packed[i]),original), "Mask assignment drift")
                    counts[rule][0] += original.any(axis=(2,3)).sum(0)
                    counts[rule][1] += original.sum(axis=(0,2,3))
            print("Reconstructed patch labels", key, flush=True)
        coverage[name] = {r:dict(frames=size*11, visible=t[0].tolist(), pixels=t[1].tolist())
                          for r,t in counts.items()}
    clips.save(OUT, dict(source=sha(study.OUT),coverage=coverage),verify)
    print("Verified teacher labels", len(record["samples"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    audit(cli.parse_args().verify)
