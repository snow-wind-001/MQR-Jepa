"""Development-only check of the HDF5-to-local renderer transition.

Restore the public initial state and goal via the original dataset entry point.
Re-render *before* any command. Compare the archived and newly rendered views
with the released visual encoder. The result includes state restoration, camera,
goal drawing, compression and preprocessing differences. It does not measure
physics prediction error, and no newly rendered frame is sent to a controller.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TASKS, check, dev_starts, read
from analysis.mqr_jepa_intact_features import spectrum
from experiments.mqr_jepa_intact_eval import (
    DEFAULT_HOME, REFERENCE, array_digest, bind_gpu, checkpoint, partitions, sha256_file, write_json,
)
from experiments.mqr_jepa_intact_world import close_world


def retrieval(reference: np.ndarray, local: np.ndarray) -> dict:
    """Identify the matching archived start using only its Euclidean embedding."""
    check(reference.shape == local.shape and reference.ndim == 2 and len(reference) > 1,
          "Expected at least two paired embeddings")
    check(np.isfinite(reference).all() and np.isfinite(local).all(), "Nonfinite encodings")
    distances = np.square(local[:, None].astype(np.float64) - reference[None, :]).mean(-1)
    self_error = distances.diagonal().copy()
    np.fill_diagonal(distances, np.inf)
    return {"mse": float(self_error.mean()), "per_slot_mse": self_error.tolist(),
            "nearest_other_mse": distances.min(1).tolist(),
            "strict_top1": int((self_error < distances.min(1)).sum()),
            "n": len(reference), "reference_spectrum": spectrum(reference),
            "local_spectrum": spectrum(local)}


def view_gap(reference: np.ndarray, local: np.ndarray) -> dict:
    """Pixel gaps are measured on the uint8 RGB scale before ImageNet preprocessing."""
    check(reference.shape == local.shape and reference.ndim == 4 and reference.shape[-1] == 3
          and reference.dtype == local.dtype == np.uint8, "Incompatible RGB batches")
    error = np.abs(reference.astype(np.int16) - local)
    return {"shape": list(reference.shape), "equal_frames": int((error.max((1, 2, 3)) == 0).sum()),
            "mae": float(error.mean()), "max": int(error.max()),
            "mae_by_slot": error.mean((1, 2, 3)).tolist(),
            "reference_digest": array_digest(reference), "local_digest": array_digest(local)}


def gl_info() -> dict:
    """Probe a separate MuJoCo context with the same EGL device as the evaluation."""
    import mujoco
    from OpenGL import GL

    ctx = mujoco.GLContext(32, 32)
    try:
        ctx.make_current()
        return {k: GL.glGetString(getattr(GL, "GL_" + k)).decode() for k in ("VENDOR", "RENDERER", "VERSION")}
    finally:
        ctx.free()


def restore(world, dataset, pairs: list[list[int]], callables: list[dict]) -> tuple:
    """Stop immediately after SWM restores state and substitutes HDF5 observations."""
    from stable_worldmodel.wrapper.default import AddPixelsWrapper

    # No action selection, policy, dynamics step, or early-termination criterion.
    with patch.object(world, "_run") as runner:
        world.evaluate(dataset=dataset, episodes_idx=[s[0] for s in pairs],
                       start_steps=[s[1] for s in pairs], goal_offset=25, eval_budget=50,
                       callables=callables, video=None)
        runner.assert_called_once()
    archive = world.infos["pixels"][:, -1].copy()
    goal = world.infos["goal"][:, -1].copy()
    frames = []
    for env in world.envs.envs:
        check(all(hasattr(env.unwrapped, item["method"]) for item in callables),
              "SWM skipped an initialization method")
        while not isinstance(env, AddPixelsWrapper):
            env = env.env
        # Includes SWM's original rendering method, image size and resampling.
        frames.append(env._get_pixels()[0]["pixels"])
    return archive, np.stack(frames), goal


@torch.inference_mode()
def collect(home: Path, task: str, train_seed: int, count: int) -> dict:
    gpu = bind_gpu()
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    import eval as evaluator
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    check(Path(evaluator.__file__).resolve() == REFERENCE / "eval.py", "Wrong upstream checkout")
    manifest, reserved = partitions(home, task, TASKS[task], count)
    cfg_path = REFERENCE / "config/eval"
    with initialize_config_dir(version_base=None, config_dir=str(cfg_path)):
        cfg = compose(config_name=task, overrides=[f"cache_dir={home}", f"eval.num_eval={count}"])
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    dataset = evaluator.get_dataset(cfg, cfg.eval.dataset_name)
    pool = read(manifest)["splits"]["test"]
    lengths = np.asarray(dataset.lengths)
    pairs = dev_starts(pool, lengths, count, 32601)
    check(not {e for e, _ in pairs}.intersection(e for v in reserved.values() for e, _ in v),
          "Official episodes cannot enter development")
    setup = OmegaConf.to_container(cfg.eval.callables, resolve=True)
    renderer = gl_info() if task in ("reacher", "cube") else None
    world = swm.World(**cfg.world, image_shape=(224, 224))
    try:
        archive, local, goal = restore(world, dataset, pairs, setup)
    finally:
        close_world(world)
    policy = checkpoint(home, task, train_seed)
    model = swm.wm.utils.load_pretrained(policy).requires_grad_(False).eval().to("cuda")
    preproc = swm.policy.BasePolicy(transform={"pixels": evaluator.img_transform(cfg)})

    def encode(images: np.ndarray) -> np.ndarray:
        processed = preproc._prepare_info({"pixels": images[:, None]})["pixels"].to("cuda")
        with sdpa_kernel_context("math"):
            return model.encode({"pixels": processed})["emb"][:, -1].cpu().numpy()

    z, z_local, z_goal = map(encode, (archive, local, goal))
    enc = retrieval(z, z_local)
    gap = float(np.square(z.astype(np.float64) - z_goal).mean())
    return {"scope": "development_start_restoration_only", "task": task, "starts": pairs, "seed": 32601,
            "train_seed": train_seed, "gpu": gpu, "torch": str(torch.__version__),
            "gl_probe": renderer, "versions": {k: importlib.metadata.version(k) for k in (
                "stable-worldmodel", "mujoco", "torchvision", "transformers")},
            "environment": {k: os.environ.get(k) for k in (
                "MUJOCO_GL", "PYOPENGL_PLATFORM", "MUJOCO_EGL_DEVICE_ID", "LP_NUM_THREADS", "SDL_VIDEODRIVER")},
            "script_digest": sha256_file(Path(__file__)), "manifest_digest": sha256_file(manifest),
            "world_digest":sha256_file(ROOT/"experiments/mqr_jepa_intact_world.py"),
            "weight_digest": sha256_file(home / "checkpoints" / policy),
            "pixels": view_gap(archive, local), "encoding": enc, "start_goal_mse": gap,
            "relative_mse": enc["mse"] / gap if gap else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--home", type=Path, default=DEFAULT_HOME)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--train-seed", type=int, default=3072)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.environ.update(STABLEWM_HOME=str(args.home.resolve()), HF_HUB_OFFLINE="1", SDL_VIDEODRIVER="dummy")
    report = collect(args.home.resolve(), args.task, args.train_seed, args.count)
    if args.out.exists() or args.verify:
        check(read(args.out) == report, "Diagnostic rerun changed")
    else:
        write_json(args.out, report)
    print(args.task, "pixel MAE", report["pixels"]["mae"], "relative MSE", report["relative_mse"],
          "retrieved", report["encoding"]["strict_top1"], "/", args.count, report["gl_probe"])


if __name__ == "__main__":
    main()
