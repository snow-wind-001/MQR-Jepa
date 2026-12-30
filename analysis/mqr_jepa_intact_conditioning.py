"""Offline action-conditioning audit for the released E1 predictor.

Hold the real initial embedding fixed. Replay only the frozen predictor under
the original first plan, a permutation of the same blocks, and controls. The
only observed target is the image after *executing the original plan*, in
slots still active at the second solve. This does not measure what would
have happened had the alternate plans actually been applied.
"""
from __future__ import annotations

import argparse
import base64
import gc
from pathlib import Path
import os
import sys
import zlib

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import audit, check, digest, read
from analysis.mqr_jepa_intact_features import inspect_identity, unpack
from experiments.mqr_jepa_intact_eval import (
    DEFAULT_HOME, bind_gpu, checkpoint, sha256_file, write_json,
)


def initial_blocks(record: dict) -> np.ndarray:
    """Verify that offline replay uses the solver's original standardized plan."""
    trace = record["trace"]
    blob = trace["initial_blocks"]
    check(blob["shape"] == [record["n_eval"], 5, 25 if record["task"] == "cube" else 10]
          and blob["dtype"] == "<f4", "Expected five standardized action blocks")
    buf = zlib.decompress(base64.b64decode(blob["zlib_base64"], validate=True))
    a = np.frombuffer(buf, dtype=np.float32).reshape(blob["shape"]).copy()
    call = trace["solver_calls"][0]
    check(np.isfinite(a).all() and digest(a) == blob["sha256"] == call["plan_sha256"]
          and [digest(row) for row in a] == call["per_slot_sha256"], "Wrong first plan")
    return a


def variants(a: torch.Tensor) -> dict[str, torch.Tensor]:
    """Controls retain the exact starting image. Permutations preserve the command multiset."""
    return {
        "executed": a,
        "swap_2_3": a[:, [0, 2, 1, 3, 4]],
        "reverse_blocks": a.flip(1),
        "repeat_mean": a.mean(1, keepdim=True).expand_as(a),
        "standardized_zero": torch.zeros_like(a),
    }


@torch.inference_mode()
def replay(model, initial: torch.Tensor, blocks: torch.Tensor) -> torch.Tensor:
    """Replay [B,5,A] commands using the upstream causal action-context convention."""
    z = initial[:, None]
    history = torch.zeros_like(blocks[:, :1])
    # In JEPA.rollout_one_step the last action entry is always overwritten
    # with the proposed action. No previous command enters the first prediction.
    for i in range(blocks.shape[1]):
        z, history = model.rollout_one_step(z, blocks[:, i], history, model.predictor.pos_embedding.size(1))
    return z[:, 1:]


def evaluate_draw(direct: dict, identity: dict, model, device: str) -> dict:
    """Check all five factual forecasts, then compare errors on the identical live slots."""
    panel = inspect_identity(direct, identity)
    trace = identity["trace"]
    n = identity["n_eval"]
    first = unpack(trace["identity_latents"][0], n)
    z = torch.as_tensor(first[:, 0], dtype=torch.float32, device=device)
    actions = torch.from_numpy(initial_blocks(identity)).to(device)
    factual = replay(model, z, actions).cpu().numpy().astype(np.float64)
    error = np.abs(factual - first[:, 2:])
    check(np.allclose(factual, first[:, 2:], rtol=2e-5, atol=1e-5),
          "Frozen predictor does not reproduce its original forecasts")
    row = {"max_replay_error": float(error.max()), "n": n, "replanned": panel["replanned"],
           "per_slot": {}, "mean_mse": {}, "slots": []}
    if not panel["replanned"]:
        return row
    idx = trace["plans"][1]["slots"]
    actual = unpack(trace["identity_latents"][1], len(idx))[:, 0]
    forecasts = {"persistence": first[idx, 0], "executed": factual[idx, -1]}
    for name, x in variants(actions).items():
        if name != "executed":
            forecasts[name] = replay(model, z, x)[:, -1].cpu().numpy().astype(np.float64)[idx]
    row["slots"] = idx
    for name, forecast in forecasts.items():
        values = np.square(actual - forecast).mean(1)
        row["per_slot"][name] = values.tolist()
        row["mean_mse"][name] = float(values.mean())
    check(np.isclose(row["mean_mse"]["executed"], panel["motion"]["forecast_mse"],
                     rtol=3e-5, atol=1e-8), "Different executed endpoint errors")
    return row


def collect(folder: Path, home: Path, gpu: str) -> dict:
    from sdpa_policy import sdpa_kernel_context
    import stable_worldmodel as swm

    design = read(folder / "summary.json")
    check(audit(folder, home) == design, "Unverified E1 panel")
    rows = {}
    model = None
    current = None
    for path in sorted(folder.glob("*-s*-e*-identity.json")):
        identity = read(path)
        check(identity["physical_gpu_uuid"] == gpu and identity["torch"] == str(torch.__version__),
              "Run the diagnostic on the same device and software")
        key = (identity["task"], identity["train_seed"])
        if key != current:
            del model
            gc.collect()
            torch.cuda.empty_cache()
            policy = checkpoint(home, *key)
            model = swm.wm.utils.load_pretrained(policy).eval().requires_grad_(False).to("cuda")
            current = key
        prefix = path.name.removesuffix("-identity.json")
        direct = read(path.with_name(prefix + "-direct.json"))
        with sdpa_kernel_context("math"):
            rows[prefix] = evaluate_draw(direct, identity, model, "cuda")
    return {"script_sha256": sha256_file(Path(__file__)),
            "action_audit_sha256": sha256_file(folder / "summary.json"),
            "unit": "surviving slots after 25 executed primitive steps", "by_draw": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--home", type=Path, default=DEFAULT_HOME)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.environ["STABLEWM_HOME"] = str(args.home.resolve())
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    gpu = bind_gpu()
    data = collect(args.folder, args.home.resolve(), gpu)
    path = args.folder / "action_conditioning.json"
    if args.verify or path.exists():
        check(data == read(path), "Action-conditioning replay changed")
    else:
        write_json(path, data)
    print("Reproduced all five forecasts in", len(data["by_draw"]), "draws")


if __name__ == "__main__":
    main()
