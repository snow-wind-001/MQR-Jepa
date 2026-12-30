"""Fit only the signed readouts on the preallocated 600 clean support trajectories."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_clean_fit as support
from experiments import mqr_jepa_clean_pusht as clean
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc
from experiments import mqr_jepa_signed_motion as signed

PROTOCOL = ROOT/"analysis/mqr_jepa_signed_live_protocol.md"
OUTPUT = clean.OUT/"signed_readouts.json"
CACHE = support.CACHE/"signed"
LOCK = "26577cb6893277b5073cf0e6d26d0117b8c5af419c2106b4cc39fe64b9aa8fe5"
PARENT = "81e25561ea45282ae2e70b8eea26bf4c3e16fb016e190b78176931c33e95a303"


def versions() -> dict:
    paths = (Path(__file__), Path(support.__file__), Path(signed.__file__), Path(signed.signed.__file__),
             PROTOCOL, support.FITTED, signed.PROTOCOL, ROOT/"analysis/mqr_jepa_intact_guarded.py")
    return dict(**support.versions(), **{str(p.resolve().relative_to(ROOT)): e1.sha256_file(p) for p in paths})


@torch.no_grad()
def run(verify: bool) -> None:
    gpu, cfg = e1.bind_gpu(), versions()
    sources, action_digest = support.verified(LOCK)
    parent = read(support.FITTED)
    check(parent["gpu"] == gpu and parent["lock"] == LOCK and e1.sha256_file(support.FITTED) == PARENT
          and parent["code"] == support.versions() and parent["images"] == e1.sha256_file(support.RENDERED)
          and parent["action_statistics"] == action_digest, "Changed clean measurements")
    CACHE.mkdir(parents=True, exist_ok=True)
    history, weights = {}, {}
    with patch.object(enc, "CACHE", support.LATENTS), \
            patch.object(signed, "METHODS", ("zero", "main", "random_sign", "online", "reverse", "mismatch")), \
            patch.object(frames, "PANELS", {"source": support.SUPPORT["support"]}):
        for w in TRAIN:
            fits = {m: signed.memory.CommandFit(.01) for m in ("main", "random_sign")}
            for d in clean.GROUPS["support"]:
                key = clean.key(w, d)
                meta = dict(parent["panels"][key]["parent"], weight=w, draw=d, panel="source")
                check(digest(np.array(meta["scaler"])) == action_digest and
                      meta["checkpoint"] == parent["weights"][str(w)]["checkpoint"], "Wrong scale or checkpoint")
                data = enc.load(key, meta)
                evidence, info = signed.cell(key, meta, data, fits)
                check(info["cold"] == (d == clean.GROUPS["support"][0]) and
                      (not info["cold"] or not evidence["observed"].any()), "Wrong start or update order")
                hashes = support.cache(CACHE/(key+".npz"), evidence, verify)
                history[key] = dict(**info, hashes=hashes)
                print("Signed support", key, info["pairs"], flush=True)
            weights[str(w)] = signed.fit_state(fits)
    check(set(history) == set(sources) and versions() == cfg and len(history) == 18, "Incorrect support")
    frames.save(OUTPUT, dict(scope="clean_support_signed_only", weights=weights, code=cfg, lock=LOCK,
                             parent=PARENT, history=history, gpu=gpu, action_statistics=action_digest), verify)
    print("Checked signed fit", len(history), e1.sha256_file(OUTPUT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.verify)
