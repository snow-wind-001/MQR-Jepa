"""Apply frozen simulated image projections to the two verified real PushT views, on CPU."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_real_origins as origins
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from experiments import mqr_jepa_recorded_content as clips

sha, storage, sim = clips.sha, clips.fit, clips.sim
fit = clips.baseline.fit
OUT, CACHE = clips.OUT/"protected", clips.CACHE/"protected"


def recording() -> dict:
    source = fit.rgb.verified(clips.OUT/"submitted.json")
    scores = fit.rgb.verified(clips.OUT/"scores.json")
    check(source["design"] == sha(clips.OUT/"design.json")
          and clips.design() == read(clips.OUT/"design.json")
          and scores["submitted"] == sha(clips.OUT/"submitted.json"), "Unsigned real video input")
    return source


def design() -> dict:
    files = [Path(__file__), Path(clips.__file__), Path(origins.__file__), origins.OUTPUT,
             ROOT/"analysis/mqr_jepa_recorded_content.py", ROOT/"analysis/mqr_jepa_protected_recording.py",
             ROOT/"test_mqr_jepa_protected_recording.py", ROOT/"analysis/mqr_jepa_protected_recording_protocol.md"]
    files += [p/(k+".json") for p, keys in ((fit.OUT, ("design", "training", "checks")),
              (clips.OUT, ("design", "submitted", "scores"))) for k in keys]
    return dict(files={str(f.relative_to(ROOT)):sha(f) for f in files}, views=list(clips.VIEWS),
                methods=list(fit.RECIPES), weights=list(TRAIN), step=128, dtype="float32")


def training() -> dict:
    return clips.baseline.trained(read(fit.OUT/"design.json")["gpu"])


def parameters(book: dict, weight: int, name: str) -> dict:
    path = fit.OUT/f"s{weight}-{name}.json"
    check(sha(path) == book["receipts"][str(weight)][name], "Unrecognized training record")
    record = read(path)
    weights = storage.retrieve(fit.location(weight, name), record["weights"])
    p = record["snapshots"]["128"]["parameters"]
    stored = {k.removeprefix("0.projector."):v for k,v in weights.items() if k.startswith("0.projector.")}
    check((record["seed"], record["name"]) == (weight, name) and len(record["history"]) == 128
          and set(stored) == set(p) and all(np.array_equal(p[k], stored[k]) for k in p),
          "Projector does not match the final checkpoint")
    return stored


@torch.inference_mode()
def project(c: np.ndarray, name: str, state: dict) -> np.ndarray:
    """FP32 observation encoding only. No state, command, or episode boundaries required."""
    check(c.dtype == np.float32 and c.ndim == 3 and c.shape[-1] == 192 and np.isfinite(c).all(),
          "Expected finite C of shape [windows, frames, 192]")
    kind = fit.RECIPES[name].image
    if kind == "fixed":
        check(not state, "Fixed mapping got weights")
        return c.copy()
    layer = fit.protected.ProtectedContent(bounded=kind != "free").eval().requires_grad_(False)
    check(set(state) == {"angle", "gain", "bias"}
          and all(v.dtype == np.float32 and np.isfinite(v).all() for v in state.values())
          and (kind != "diagonal" or not state["angle"].any()), "Bad protected view")
    layer.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()})
    return layer(torch.from_numpy(c)).numpy()


def inputs(source: dict, view: str) -> dict:
    return storage.retrieve(clips.CACHE/(view+".npz"), source["views"][view])


def submit(verify: bool) -> None:
    source, book, cfg = recording(), training(), design()
    sim.save(OUT/"design.json", cfg, verify)
    views = {v:inputs(source, v)["reference"] for v in clips.VIEWS}
    result = {}
    for w in TRAIN:
        for name in fit.RECIPES:
            state = parameters(book, w, name)
            for view, c in views.items():
                key = f"{view}-s{w}-{name}"
                z = project(c, name, state)
                result[key] = storage.retain(CACHE/(key+".npz"), dict(z=z, idx=clips.indices(z)), verify)
        print("Projected held camera sequences", w, flush=True)
    check(cfg == design(), "Changed camera experiment")
    sim.write(OUT/"submitted.json", dict(design=sha(OUT/"design.json"), panels=result), verify)
    print("Verified frozen simulated projections", len(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    submit(parser.parse_args().verify)
