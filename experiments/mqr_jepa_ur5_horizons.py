"""Precommit every command-response prediction before revealing a UR5 sensor batch."""
from __future__ import annotations

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_ur5_response as earlier
from mqr.jepa import response_horizons as study

sha, storage, receipt = earlier.sha, earlier.storage, earlier.receipt
OUT, CACHE = earlier.OUT.parent / "horizons", earlier.CACHE.parent / "horizons"
DESIGN = "18ef8b1426a479a40ab09af346174cf446d37b0be8f273c3673ba8cda1df1cd2"
PARENT = "b6dff82c33445ce417949f77869547236ff9f145fc22191740dfcca1c23d5bdc"
SCORES = "f4fd69b4a134759a5bc4f7b802af7ca46776bb99de79980d11e58f39d371000a"


def folders(pilot: bool) -> tuple[Path, Path]:
    return (CACHE / "pilot", CACHE / "pilot") if pilot else (OUT, CACHE / "live")


def design(gpu: str) -> dict:
    paths = (Path(__file__), Path(study.__file__), ROOT / "analysis/mqr_jepa_ur5_horizons.py",
             ROOT / "analysis/mqr_jepa_ur5_horizons_protocol.md", ROOT / "test_mqr_jepa_ur5_horizons.py")
    base = earlier.OUT / "design.json"
    old = earlier.design(gpu)
    check(sha(base) == DESIGN and read(base) == old and sha(base.with_name("submitted.json")) == PARENT
          and sha(base.with_name("scores.json")) == SCORES, "Changed earlier UR5 study")
    return dict(parent=DESIGN, previous=PARENT, scores=SCORES, gpu=gpu,
                methods=list(study.METHODS), primary=study.PRIMARY, tiers=list(study.TIERS),
                weights="peak^-4 / horizon", lags=list(study.LAGS), order="3 blocks, 1%, adjacent",
                code={str(p.relative_to(ROOT)): sha(p) for p in paths})


@torch.inference_mode()
def submit(args) -> None:
    gpu = storage.bind()
    out, cache = folders(args.pilot)
    spec = design(gpu)
    save = storage.clips.save
    save(out / "design.json", spec, args.verify)
    print("Locked UR5 horizons", sha(out / "design.json"), flush=True)
    n, groups = earlier.blocks(args.pilot)
    x = earlier.commands(0, n)
    model = study.MultiHorizon(x, earlier.labels(0, n, x))
    record = dict(design=sha(out / "design.json"), support=model.support, blocks={})
    for i in groups:
        q = earlier.commands(i, i+4)
        data = earlier.pack(model.weights())
        order = model.record()
        results = model.predict(q)
        check(set(results) == set(study.METHODS), "Missing displacement methods")
        for method, predictions in results.items():
            for h in study.LAGS:
                v = predictions[h]
                check(v.shape == (int(q.mask(h).sum()), 2) and torch.isfinite(v).all(), "Bad response")
                data[f"{method}_{h}"] = v.cpu().numpy()
        arrays = storage.retain(cache / f"{i}.npz", data, args.verify)
        path = out / f"batch-{i}.json"
        save(path, dict(order=order, lengths=q.lengths.tolist(), requests=digest(q.u.cpu().numpy()),
                        arrays=arrays), args.verify)
        committed = sha(path)
        update = model.reveal(earlier.labels(i, i+4, q))
        record["blocks"][str(i)] = dict(commit=committed, update=update,
            next={k: digest(v) for k, v in earlier.pack(model.weights()).items()})
        print("Submitted UR5 horizons", i, flush=True)
    storage.retain(cache / "final.npz", earlier.pack(model.weights()), args.verify)
    check(spec == design(gpu), "Changed UR5 conditions")
    receipt.seal(out / "submitted.json", record, args.verify)
    print("Verified UR5 horizons", len(groups), len(study.METHODS), flush=True)


if __name__ == "__main__":
    submit(earlier.options())
