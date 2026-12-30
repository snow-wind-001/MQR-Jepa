"""Reproduce development P0 observations and both physical option outcomes.

Run the original episode generator with a single checksum arm. Cache arrays
without pickles for bounded-memory development. No phase, target, simulator
state or counterfactual outcome is an input to a decision. This is the local
public-pulse ContactServo task, separate from official visual E1.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import mqr_jepa_route_a_p0 as runner
from mqr.jepa import route_a_p0_memory as p0

CHECK_ARM = "commutative_accumulator"
TAPES = ROOT / ".external/jepa-study/cache/innovation"
BASE = runner.DEFAULT_OUT_DIR / "p0_cells"


def bits(x: dict) -> dict:
    """Extract time-independent outcomes that must match the main P0 reference."""
    if isinstance(x, dict):
        return {k: bits(v) for k, v in x.items() if k != "resources" and
                (isinstance(v, dict) or k.endswith("_bits") or k in ("success", "delivery", "correct_decision"))}
    return x


def reference(row: dict) -> dict:
    return {"health": row["jepa_backbone_health"], "gates": row["antishortcut_gates"],
            "geometry": row["geometry"], "bits": {k: bits(v[CHECK_ARM]) for k, v in row["suites"].items()}}


def array_digest(x: np.ndarray) -> str:
    """Bind each tensor with its dtype and shape independently of zip timestamps."""
    return sha256(str((x.dtype.str, x.shape)).encode() + x.tobytes()).hexdigest()


def paths(root: Path, seed: int) -> tuple[Path, Path]:
    if seed not in runner.DEV_SEEDS:
        raise ValueError("Only P0 development draws are eligible")
    return root/f"tape-{seed}.npz", root/f"tape-{seed}.json"


def load(root: Path, seed: int, require_reference: bool = False) -> tuple[dict, dict]:
    saved, receipt = paths(root, seed)
    info = json.loads(receipt.read_text())
    if (info["seed"] != seed or info["code"] != runner._code_hashes()
            or info["extractor"] != sha256(Path(__file__).read_bytes()).hexdigest()):
        raise ValueError("Tape source mismatch")
    with np.load(saved, allow_pickle=False) as fp:
        arrays = {k: fp[k] for k in fp.files}
    if {k: array_digest(a) for k,a in arrays.items()} != info["array_sha256"]:
        raise ValueError("Changed development arrays")
    original = BASE / f"p0-{seed}.json"
    if require_reference or original.exists():
        raw = json.loads(original.read_text())
        if (raw["split"] != "dev" or raw["seeds"] != [seed] or raw["environment"]["code_sha256"] != info["code"]
                or reference(raw["per_seed_records"][0]) != info["reference"]):
            raise ValueError("Reference feedback, backbone, geometry or gates changed")
    return arrays, info


def collect(root: Path, seed: int) -> None:
    """Keep the original RNG path, intervening only to retain completed observations."""
    path, receipt = paths(root, seed)
    if path.exists() or receipt.exists():
        raise FileExistsError("Preserve prior development tapes")
    root.mkdir(parents=True, exist_ok=True)
    adapter = p0.SharedFrozenJEPABackbone.encode_episodes_inplace
    branches = p0._precompute_branch_outcomes
    original = p0._eval_arm_on_episodes_live_mujoco
    blocks = {}
    matrices = {}
    snapshots = []
    evidence = {}
    code = runner._code_hashes()
    extractor = sha256(Path(__file__).read_bytes()).hexdigest()

    def capture(net, episodes):
        adapter(net, episodes)
        ep = episodes[0]
        if ep.suite not in ("jepa_pretrain", "T1", "T2", "T3"):
            return
        if ep.suite == "jepa_pretrain":
            evidence["idle"] = float(net.idle_dz.item())
        key = ep.phase_name
        if key in blocks or any(e.phase_name != key for e in episodes):
            raise ValueError("Nonunique episode block")
        snapshots.append(net.fingerprint())
        arrays = {
            "offsets": np.cumsum([0, *(len(e.delta_seq) for e in episodes)]),
            "innovation": np.concatenate([e.delta_seq for e in episodes]),
            "encoder": np.concatenate([e.z_seq for e in episodes]),
            "public": np.concatenate([e.prefix_obs[:, -4:] for e in episodes]),
            "pairs": np.array([e.pair_id for e in episodes]),
        }
        for label, value in arrays.items():
            matrices[key+"."+label] = value
        blocks[key] = {"kind": ep.suite, "split": ep.split, "n": len(episodes),
                       "input_sha256": sha256(b"".join(bytes.fromhex(p0.episode_content_hash(e))
                                                         for e in episodes)).hexdigest()}

    def retain(episodes, outcomes):
        key = episodes[0].phase_name
        if len(episodes) != blocks[key]["n"]:
            raise ValueError("Only retain complete blocks")
        values = [[row[i] for i in (-1, 1)] for row in outcomes]
        matrices[key+".outcomes"] = np.array([[(o.success, o.delivered) for o in row] for row in values],
                                             dtype=np.bool_)
        blocks[key]["commands_sha256"] = sha256(b"".join(
            bytes.fromhex(o.actions_sha256) for row in values for o in row)).hexdigest()

    def training(env, geometry, episodes):
        options = branches(env, geometry, episodes)
        if episodes[0].split == "train":
            retain(episodes, options)
        return options

    def evaluate(env, geometry, arm, episodes, **kwargs):
        key = episodes[0].phase_name
        if key+".outcomes" not in matrices:
            options = branches(env, geometry, episodes)
            retain(episodes, options)
            kwargs["verify_against_branch_table"] = options
        return original(env, geometry, arm, episodes, **kwargs)

    with patch.object(p0, "P0_ARM_NAMES", (CHECK_ARM,)), \
            patch.object(p0.SharedFrozenJEPABackbone, "encode_episodes_inplace", capture), \
            patch.object(p0, "_precompute_branch_outcomes", training), \
            patch.object(p0, "_eval_arm_on_episodes_live_mujoco", evaluate):
        row = p0.run_single_seed_p0(seed, p0.P0ProtocolConfig(train_device="cuda:0"), progress=print)
    if (len(set(snapshots)) != 1 or not row["backbone_immutable_verified"] or len(blocks) != 21
            or any(k+".outcomes" not in matrices for k,v in blocks.items() if v["kind"] != "jepa_pretrain")
            or runner._code_hashes() != code or sha256(Path(__file__).read_bytes()).hexdigest() != extractor):
        raise ValueError("Changed sources, missing blocks or inconsistent backbone")
    info = {"seed": seed, "scope": "development_only_p0", "code": code, "extractor": extractor,
            "backbone": snapshots[0], "blocks": blocks, "reference": reference(row), **evidence,
            "gpu": os.environ["CUDA_VISIBLE_DEVICES"], "array_sha256": {k: array_digest(v) for k,v in matrices.items()}}
    with path.open("xb") as fp:
        np.savez(fp, **matrices)
    with receipt.open("x") as fp:
        json.dump(info, fp, allow_nan=False, sort_keys=True, indent=2, default=runner._json_default)
    load(root, seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=runner.DEV_SEEDS, required=True)
    parser.add_argument("--root", type=Path, default=TAPES)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        runner.validate_compute_device("cuda:0", 1)
    for seed in args.seeds:
        if not args.verify:
            collect(args.root, seed)
        _, info = load(args.root, seed, require_reference=args.verify)
        print("TAPE", seed, len(info["blocks"]), "blocks", "reference present",
              (BASE / f"p0-{seed}.json").exists(), flush=True)


if __name__ == "__main__":
    main()
