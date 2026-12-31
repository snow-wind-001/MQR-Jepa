"""Commit second-stage action queues for each independent feedback-key refit."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_visual_control as base
from experiments import mqr_jepa_visual_keys as fits

archive, seal, keys = base.archive, base.seal, fits.keys
METHODS = tuple(keys.VARIANTS)


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        root = base.native.CACHE/"key_control"/f"trial{pilot}"
        return root, root/"arrays"
    return base.native.OUT/"key_control", base.native.CACHE/"key_control"


def design(pilot: int, gpu: str) -> tuple[dict, dict]:
    """Require signed parent training and the original full control suite before opening."""
    trial = int(bool(pilot))
    parent, cache = fits.paths(trial)
    cfg, _ = fits.spec(trial, gpu)
    sub, checkup = signed(parent/"submitted.json"), signed(parent/"audit.json")
    check(cfg == read(parent/"design.json") and sub["design"] == sha(parent/"design.json")
          and checkup["submitted"] == sha(parent/"submitted.json") and (trial or cfg["control"]),
          "Key refits incomplete or gate closed")
    control, _ = base.paths(trial)
    config = base.design(trial, gpu, cfg["source"])
    check(config == read(control/"design.json") and signed(control/"submitted.json")["design"]
          == sha(control/"design.json") and signed(control/"audit.json")["submitted"]
          == sha(control/"submitted.json"), "Different reference policy")
    bank = {}
    for name, (kind, key) in keys.VARIANTS.items():
        k = "0-"+name
        path = parent/"fits"/(k+".json")
        audit = parent/"checks"/(k+".json")
        item = signed(path)
        check(item["name"] == k and item["design"] == sub["design"]
              and sha(path) == sub["fits"][k] == signed(audit)["parent"]
              and checkup["checks"][k] == sha(audit), "Changed predictor")
        state = archive.retrieve(cache/(k+".npz"), item["fit"])
        state.pop("trace")
        network = base.vp.Observer(kind)
        network.load_state_dict({a: torch.as_tensor(t) for a, t in state.items()})
        bank[name] = network.eval().requires_grad_(False)
    files = (Path(__file__), ROOT/"analysis/mqr_jepa_visual_key_control.py",
             ROOT/"test_mqr_jepa_visual_key_control.py")
    return dict(pilot=pilot, gpu=gpu, methods=list(METHODS), seed=0, groups=config["groups"],
                scale=config["scale"], ref=sha(control/"audit.json"), fit=sha(parent/"audit.json"),
                source={str(f.relative_to(ROOT)): sha(f) for f in files}), bank


@torch.no_grad()
def prepare(bank: dict, history: base.vp.History) -> np.ndarray:
    """Compute per-origin corrections without exposing the goal or the second queue."""
    features = {k: keys.features(history, k) for k in keys.KEYS}
    states = [bank[k].estimate(features[keys.VARIANTS[k][1]]).residual for k in METHODS]
    return torch.stack(states).cpu().double().numpy()


@torch.inference_mode()
def main() -> None:
    args = base.live.study.options()
    cfg, bank = design(args.pilot, base.training.data.visual.setup())
    root, cache = paths(args.pilot)
    seal(root/"design.json", cfg, False)
    fingerprint = sha(root/"design.json")
    bank = {k: v.cuda() for k, v in bank.items()}
    records = {}
    for k, g in cfg["groups"].items():
        path = root/"plans"/(k+".json")
        ready = path.with_suffix(".verified.json") if args.verify else path
        if not (args.resume and ready.exists()):
            raw, source = base.source(k, g)
            ids, h = base.extract(raw)
            states = prepare(bank, h)
            nominal = base.queue(raw["1_command"], np.asarray(cfg["scale"]))
            candidates = np.stack([base.coast.cancel_impulse(nominal, s) for s in states])
            arrays = archive.retain(cache/(k+".npz"), dict(slots=ids, residual=states, queues=candidates),
                                    args.verify)
            seal(path, dict(key=k, design=fingerprint, source=source, arrays=arrays,
                            observed=[digest(t.cpu().numpy()) for t in h]), args.verify)
            print("Submitted Reacher key queues", k, flush=True)
        record = signed(path) if args.verify else read(path)
        check(record["design"] == fingerprint and record["key"] == k, "Incorrect panel")
        records[k] = sha(path)
    seal(root/"submitted.json", dict(design=fingerprint, panels=records), args.verify)


if __name__ == "__main__":
    main()
