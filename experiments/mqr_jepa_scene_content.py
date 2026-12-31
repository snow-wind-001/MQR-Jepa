"""Fit spatial probes on the isolated PushT scenes, using only two training frames per clip."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_push_scene_data as data
from mqr.jepa import patch_content as patch
from mqr.jepa import scene_content as content
from mqr.jepa import visible_content as global_head

archive, seal = data.archive, data.seal


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        trial = data.base.CACHE/"scene_content"/f"trial{pilot}"
        return trial, trial/"arrays"
    return data.base.OUT/"scene_content", data.base.CACHE/"scene_content"


class Clips:
    """Verified data reader. Use views with explicit fields and source partition."""

    def __init__(self, pilot: int) -> None:
        self.pilot = int(bool(pilot))
        self.root, self.cache = data.paths(self.pilot)
        self.record = signed(self.root/"submitted.json")
        self.spec = read(self.root/"design.json")
        self.audit = signed(self.root/"audit.json")
        check(self.record["design"] == sha(self.root/"design.json") and
              self.audit["submitted"] == sha(self.root/"submitted.json")
              and self.spec["pilot"] == self.pilot and
              all(sha(ROOT/k) == v for k, v in self.spec["code"].items()), "Unverified scene features")
        self.identity = sha(self.root/"audit.json")
        self.group = {e: j for e, j, n in signed(data.manifest.OUT/"submitted.json")["inventory"]}

    def families(self, part: str) -> np.ndarray:
        return np.array([self.group[e] for e, _ in self.spec["layout"][part]])

    def clips(self, part: str, fields: tuple[str, ...]) -> dict:
        """Read a subset of columns without exposing any other partitions."""
        if part not in data.PARTS or not fields or len(set(fields)) != len(fields):
            raise ValueError("Unknown partition or repeated field")
        columns = {k: [] for k in fields}
        for role, key, rows in data.chunks(self.spec):
            if role != part:
                continue
            receipt = self.root/"receipts"/(key+".json")
            check(sha(receipt) == self.record["chunks"][key] == self.audit["checks"][key]["receipt"],
                  "Mismatched archive and audit")
            meta = signed(receipt)
            check(meta["design"] == self.record["design"], "Wrong dataset")
            arrays = archive.retrieve(self.cache/(key+".npz"), meta["arrays"])
            for k in fields:
                check(len(rows) == len(arrays[k]), "Changed example count")
                columns[k].append(arrays[k])
        return {k: np.concatenate(v) for k, v in columns.items()}


def design(pilot: int, gpu: str, source: Clips) -> dict:
    files = [Path(__file__), Path(content.__file__), Path(content.region_masks.__file__),
             Path(patch.__file__), Path(global_head.__file__), ROOT/"analysis/mqr_jepa_scene_content.py",
             ROOT/"analysis/mqr_jepa_scene_content_protocol.md", ROOT/"test_mqr_jepa_scene_content.py"]
    return dict(pilot=pilot, source=source.identity, gpu=gpu, threshold=content.THRESHOLD,
                layers=list(data.PATCHES), code={str(k.relative_to(ROOT)): sha(k) for k in files})


def poses(x: dict) -> content.Pose:
    return content.measured(x["measured"][:, [0, 5]].reshape(-1, 2, 9))


def visual(x: dict) -> np.ndarray:
    return x["z"][:, [0, 5]].reshape(-1, 192)


def fit(x: dict, device: str) -> dict:
    truth = poses(x)
    linear = global_head.fit(visual(x)[truth.valid], truth.values[truth.valid], device=device)
    y = content.local_targets(x["binary"].reshape(-1, 2, 224, 28))
    maps = {"global": linear}
    for name in data.PATCHES:
        maps[name] = patch.fit(x[name].reshape(-1, 192), y.reshape(-1, content.LOCAL), device=device)
        print("Fitted scene probe", name, flush=True)
    return {k+"_"+axis: getattr(r, axis) for k, r in maps.items() for axis in content.Map._fields}


def head(weights: dict, key: str) -> content.Map:
    return content.Map(weights[key+"_weight"], weights[key+"_bias"])


def predict_frames(x: dict, weights: dict) -> dict:
    records = {}
    for name in data.PATCHES:
        # Mixing different rows is forbidden, even when the frames refer to the same clip.
        frames = x[name].reshape(-1, 256, 192)
        pred = [content.decode(frames[j:j+64], head(weights, name)) for j in range(0, len(frames), 64)]
        records[name] = content.Pose(*(np.concatenate(items) for items in zip(*pred, strict=True)))
    records["global"] = content.projected(visual(x), head(weights, "global"))
    records["rollout"] = content.projected(x["prediction"][:, 0, -1], head(weights, "global"))
    return {name+"_"+axis: getattr(v, axis) for name, v in records.items() for axis in content.Pose._fields}


def main() -> None:
    import cv2
    cv2.setNumThreads(1)
    args, gpu = data.video.options(), data.lewm.visual.setup()
    book = Clips(args.pilot)
    root, cache = paths(args.pilot)
    cfg = design(args.pilot, gpu, book)
    seal(root/"design.json", cfg, False)
    x = book.clips("fit", (*data.PATCHES, "binary", "measured", "z"))
    weights = fit(x, "cuda:0")
    del x
    records = {"heads": archive.retain(cache/"heads.npz", weights, args.verify)}
    for part in ("calibration", "diagnostic"):
        y = book.clips(part, (*data.PATCHES, "z", "prediction"))
        records[part] = archive.retain(cache/(part+".npz"), predict_frames(y, weights), args.verify)
        print("Submitted content", part, flush=True)
    check(design(args.pilot, gpu, Clips(args.pilot)) == cfg, "Changed feature source or implementation")
    seal(root/"submitted.json", dict(design=sha(root/"design.json"), arrays=records), args.verify)


if __name__ == "__main__":
    main()
