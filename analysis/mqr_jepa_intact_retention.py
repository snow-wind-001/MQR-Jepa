"""Independently reconstruct the actor history feature and its t=25 gain."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import audit, paired, read, check
from analysis.mqr_jepa_intact_conditioning import initial_blocks
from analysis.mqr_jepa_intact_effects import compare
from analysis.mqr_jepa_intact_features import unpack
from analysis.mqr_jepa_intact_replan import axis
from experiments import mqr_jepa_intact_reset as reset
from experiments.mqr_jepa_intact_eval import DEFAULT_HOME, sha256_file, write_json


def reconstruct(first: np.ndarray, now: np.ndarray, cfg: dict) -> float:
    """Single-row NumPy equivalent using polar instead of rank-one rotation updates."""
    mode = cfg["mode"].removeprefix("retention_")
    remaining = now[1] - now[0]
    if np.linalg.norm(remaining) <= 1e-6:
        return 1.
    if mode == "fixed":
        c = .5
    else:
        if mode == "observed":
            h = now[0] - first[0]
        elif mode == "error":
            h = first[-1] - now[0]
        elif mode == "last":
            diff = first[-1] - first[-2]
            scale = max(np.linalg.norm(first[1]-first[0]), 1e-6) / np.sqrt(5.)
            h = diff / np.hypot(np.linalg.norm(diff), scale)
        else:
            check(mode in ("ring", "swap", "sum", "endpoint", "reverse"), "Unknown control")
            h = axis(first, "replan_" + mode)
        norm = np.linalg.norm(h)
        if norm <= 1e-6:
            return 1.
        cosine = np.dot(h / norm, remaining / np.linalg.norm(remaining))
        c = (1. - np.clip(cosine, -1., 1.)) / 2.
    return float(1. + (1 if mode == "reverse" else -1) * cfg["gain"] * c)


def embed(blocks: np.ndarray, weights: dict) -> np.ndarray:
    """NumPy evaluation of released 1x1 convolution and two dense layers."""
    def linear(name: str, matrix: np.ndarray) -> np.ndarray:
        w = weights[name+".weight"]
        return matrix @ w.reshape(len(w), -1).T + weights[name+".bias"]

    value = linear("embed.0", linear("patch_embed", blocks.astype(np.float64)))
    return linear("embed.2", value / (1. + np.exp(-value)))


def load_encoder(home: Path, task: str, seed: int) -> dict:
    import torch

    manifest = read(home/"meta/e1_MANIFEST.json")
    pack, = [r for r in manifest["training_seeds"] if r["seed"] == seed]
    obj, = [r for r in pack["shards"] if r["task"] == task]
    path = home/obj["path"]
    check(sha256_file(path) == obj["sha256"], "Modified released weight file")
    weights = torch.load(path, weights_only=True, map_location="cpu")
    return {k.removeprefix("action_encoder."):v.double().numpy()
            for k,v in weights.items() if k.startswith("action_encoder.")}


def draw(direct: dict, identity: dict, r: dict, weights: dict) -> dict:
    for row in (direct, identity, r):
        reset.validate(row, direct.get("paired_reset"))
    paired(direct, identity)
    match = paired(direct, r)
    config = r["adapter"]
    check(config["sources"] == {p:sha256((ROOT/p).read_bytes()).hexdigest()
                                 for p in ("mqr/jepa/intact_retention.py",
                                           "experiments/mqr_jepa_intact_retention.py")},
          "Incorrect actor adapter sources")
    plans = r["trace"]["plans"]
    check(not set(plans[0]).intersection(("factor", "before", "after", "actor_block")),
          "Actor received an earlier intervention")
    n = match["replanned"]
    # The generic trace counts processed rows. Only one variant explicitly
    # computes a prediction error, and none trains weights across episodes.
    match.update(processed=n, uses_endpoint_error=n if r["mode"] == "retention_error" else 0,
                 uses_path=n if r["mode"] in ("retention_ring", "retention_swap",
                                               "retention_sum", "retention_reverse") else 0,
                 changed_history=plans[-1]["nonzero_updates"])
    if len(plans) == 1:
        return {**match, "factor":[], "max_feature_error":0., "max_update_error":0.}
    item = plans[1]
    slots = item["slots"]
    check(item["actor_block"] == 0 and item["coefficient_bytes"] == 4*len(slots), "Wrong intervention")
    x, y = identity["trace"]["identity_latents"]
    first, second = unpack(x, r["n_eval"])[slots], unpack(y, len(slots))
    check(np.allclose(first[:,1], second[:,1], rtol=1e-4, atol=1e-4), "Goal changed")
    coef = np.array([reconstruct(a, b, config) for a, b in zip(first, second)])
    before, after = np.array(item["before"]), np.array(item["after"])
    block = initial_blocks(identity)[slots, -1]
    expected = embed(block, weights)
    check(before.shape == after.shape == expected.shape and
          np.allclose(expected, before, rtol=2e-5, atol=1e-5), "Unexpected input embedding")
    adjusted = before * coef[:, None]
    check(np.allclose(coef, item["factor"], rtol=1e-5, atol=2e-6)
          and np.allclose(adjusted, after, rtol=1e-5, atol=1e-5), "Unexpected actor gain")
    check(np.all(np.abs(coef-1.) <= config["gain"]+1e-6) and
          item["nonzero_updates"] == int((before != after).any(1).sum()), "Gain or count mismatch")
    return {**match, "factor":item["factor"], "max_feature_error":float(np.max(np.abs(expected-before))),
            "max_update_error":float(np.max(np.abs(adjusted-after)))}


def report(folder: Path, home: Path) -> dict:
    check(audit(folder, home) == read(folder/"summary.json"), "Mismatched control summary")
    results = {}
    encoders = {}
    for path in sorted(folder.glob("*-s*-e*-direct.json")):
        key = path.stem.removesuffix("-direct")
        ids = read(folder/f"{key}-identity.json")
        direct = read(path)
        model = (direct["task"], direct["train_seed"])
        if model not in encoders:
            encoders[model] = load_encoder(home, *model)
        rows = {r["mode"]:r for r in (read(p) for p in folder.glob(f"{key}-retention_*.json"))}
        check("retention_ring" in rows, "No main arm")
        cells = {k:draw(direct, ids, r, encoders[model]) for k,r in rows.items()}
        comparisons = {k:compare(rows["retention_ring"], r) for k,r in rows.items() if k!="retention_ring"}
        results[key] = {"controls":comparisons, "draws":cells}
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--home", type=Path, default=DEFAULT_HOME)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    result = report(args.folder, args.home)
    target = args.folder/"retention_replay.json"
    if target.exists() or args.verify:
        check(read(target) == result, "Replay changed")
    else:
        write_json(target, result)
    for k,v in result.items():
        r = v["draws"]["retention_ring"]
        print(k, r["replanned"], r["rescued"], r["harmed"], r["max_feature_error"], r["max_update_error"])


if __name__ == "__main__":
    main()
