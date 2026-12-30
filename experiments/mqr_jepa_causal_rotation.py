"""Causal, trajectory-wise isometries of previously verified INTACT predictions."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_motion_channel as reference
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_motion_channel as old
from experiments import mqr_jepa_temporal_planes as archive
from mqr.jepa import causal_rotation as cr

OUTPUT = old.frames.OUT/"causal_rotation.json"
CACHE = old.enc.HOME/"cache/pusht-causal-rotation"
PROTOCOL = ROOT/"analysis/mqr_jepa_causal_rotation_protocol.md"


def versions() -> dict:
    files = (Path(__file__), Path(cr.__file__), PROTOCOL, ROOT/"test_mqr_jepa_causal_rotation.py",
             old.OUTPUT, Path(reference.__file__), reference.OUTPUT, Path(old.__file__),
             ROOT/"mqr/jepa/arrival_memory.py", Path(old.prior.__file__), Path(archive.__file__))
    return {**old.versions(), **{str(p.resolve().relative_to(ROOT)): old.e1.sha256_file(p) for p in files}}


def cached(path: Path, key: str, hashes: dict, subset: tuple) -> dict:
    with np.load(path/(key+".npz"), allow_pickle=False) as f:
        arrays = {k: f[k] for k in subset}
    check(all(hashes[k] == digest(v) for k, v in arrays.items()), "Input drift "+key)
    return arrays


@torch.no_grad()
def predict(model, start: torch.Tensor, goal: torch.Tensor, issued: torch.Tensor,
            predictions: torch.Tensor) -> tuple[dict, int]:
    """No measurements from this solve are accepted at the readout."""
    forecast, used = cr.sequence(start, predictions, old.NAMES)
    actions = []
    for k in range(1, 5):
        values = old.prior.actor(model, forecast[:, k-1].transpose(0, 1), goal, issued[:, k-1], k)
        check((values[0]-issued[:, k]).abs().max().item() < 1.e-4, "Different actor")
        actions.append(values.transpose(0, 1))
    return dict(forecast=forecast.cpu().numpy(), action=torch.stack(actions, 1).cpu().numpy()), used


def execute(verify: bool) -> None:
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    gpu = old.e1.bind_gpu()
    setup = versions()
    receipt = read(old.OUTPUT)
    check(receipt["code"] == old.versions() and receipt["gpu"] == gpu and receipt["methods"] == list(old.NAMES)
          and len(receipt["records"]) == 36, "Incorrect reference")
    inputs = old.prior.inputs()[0]
    records = {}
    CACHE.mkdir(exist_ok=True, parents=True)
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            checkpoint = old.e1.checkpoint(old.enc.HOME, "pusht", w)
            sha = old.e1.sha256_file(old.enc.HOME/"checkpoints"/checkpoint)
            model = swm.wm.utils.load_pretrained(checkpoint).requires_grad_(False).eval().to(old.metric.DEVICE)
            for key, meta in sorted(inputs.items()):
                if meta["panel"] == "source" or meta["weight"] != w:
                    continue
                check(meta["checkpoint"] == sha, "Changed INTACT weights")
                example = cached(old.enc.CACHE, key, meta["sha256"], ("start", "goal", "commands", "path"))
                p = cached(old.CACHE, key, receipt["records"][key]["arrays"], ("forecast",))["forecast"]
                check(np.array_equal(p[:, :, 0], example["path"][100:]), "Different JEPA path")
                z, g, u = [torch.as_tensor(example[k][100:], device=old.metric.DEVICE)
                           for k in ("start", "goal", "commands")]
                arrays, used = predict(model, z, g, u, torch.as_tensor(p, device=z.device))
                check(all(np.all(np.isfinite(a)) for a in arrays.values()), "Invalid forecast")
                hashes = archive.store(CACHE/(key+".npz"), arrays, verify)
                records[key] = dict(panel=meta["panel"], weight=w, draw=meta["draw"], rows=len(z),
                                    bytes=used, arrays=hashes)
                print("Locked rotations", key, flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(setup == versions() and set(records) == set(receipt["records"]), "Incomplete transfers")
    old.frames.save(OUTPUT, dict(gpu=gpu, code=setup, methods=list(cr.NAMES), records=records), verify)
    print("Verified rotations", len(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    execute(parser.parse_args().verify)
