"""Measure cross-renderer content on disjoint Reacher starts. No rollout or actor."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intact_render as render
from analysis.mqr_jepa_intact_audit import check, dev_starts, digest, read
from analysis.mqr_jepa_intact_features import spectrum
from experiments.mqr_jepa_intact_eval import (
    DEFAULT_HOME as HOME, REFERENCE, TRAINING_SEEDS, bind_gpu, checkpoint, sha256_file, write_json,
)
from experiments.mqr_jepa_intact_world import close_world
from mqr.jepa import view_memory as memory

DEV = ROOT/"analysis/results/mqr_jepa_v4/route_a/e1_development"
SUPPORT = DEV/"render-reacher.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_reacher_views_protocol.md"
OUTPUT = DEV/"reacher_views.json"


def split(lengths: np.ndarray) -> tuple[list, list, dict]:
    manifest = HOME/"cache/dev-v2-reacher-400.json"
    old = read(SUPPORT)
    check(old["manifest_digest"] == sha256_file(manifest), "Calibration source drift")
    partitions = read(manifest)["splits"]
    public = list((HOME/"CLEAR-LeWM/manifests/v0.8/reacher").glob("*-n100.json"))
    check(len(public) == 6, "Missing public protocol")
    clear = {r["episode_id"] for p in public for r in read(p)["pairs"]}
    pool = partitions["test"]
    support = dev_starts(pool, lengths, 16, 32601)
    check(support == old["starts"], "Invalid calibration starts")
    ids = {e for e, _ in support}
    prior = {e for e, _ in dev_starts(pool, lengths, 100, 32171)}
    available = sorted(set(pool)-ids-prior-clear)
    test = dev_starts(available, lengths, 64, 33913)
    check(len({e for e, _ in test+support}) == 80
          and not set(partitions["val"]).intersection(e for e, _ in test+support),
          "Not disjoint from E1 or support")
    return support, test, dict(manifest=old["manifest_digest"], support_clear_overlap=len(clear & ids),
                               support_preflight_overlap=len(prior & ids), evaluation_overlap=0,
                               public={p.name: sha256_file(p) for p in public})


def capture(cfg, dataset, pairs: list, callables: list) -> tuple:
    """Use SWM restore, then check the actual landmark and the invisible, unrelated marker."""
    import h5py
    import hdf5plugin  # noqa: F401
    import stable_worldmodel as swm
    from stable_worldmodel.wrapper.default import AddPixelsWrapper

    world = swm.World(**cfg.world, image_shape=(224, 224))
    try:
        archive, local, goal = render.restore(world, dataset, pairs, callables)
        with h5py.File(HOME/"datasets/reacher.h5") as f:
            for i, (env, (ep, step)) in enumerate(zip(world.envs.envs, pairs, strict=True)):
                obj = env.unwrapped
                idx = int(f["ep_offset"][ep])+step
                check(np.array_equal(archive[i], f["pixels"][idx])
                      and np.array_equal(goal[i], f["pixels"][idx+25]), "Bad pixel or goal source")
                for k in ("qpos", "qvel", "finger_pos"):
                    check(np.array_equal(obj.info[k], f[k][idx]), f"Wrong initial {k}")
                check(np.array_equal(obj.env.task.target_qpos, f["qpos"][idx+25]), "Wrong target")
                # Diagnostic intervention after all original images are collected. No policy runs.
                physics = obj.env.physics
                physics.named.model.geom_pos["target", :2] = f["target_pos"][idx]
                physics.forward()
                check(np.allclose(obj.info["target_pos"], f["target_pos"][idx], atol=1.e-10),
                      "Failed to place marker")
                while not isinstance(env, AddPixelsWrapper):
                    env = env.env
                check(np.array_equal(env._get_pixels()[0]["pixels"], local[i]),
                      "Random marker is visible or affects rendering")
    finally:
        close_world(world)
    return archive, local, goal


def corrections(support: tuple, match: np.ndarray, local: np.ndarray) -> tuple[dict, np.ndarray, dict]:
    """Two privileged replacements diagnose the cause and are never returnable controls."""
    from scipy.ndimage import maximum_filter

    source, live, future = support
    fields = dict(spatial=memory.bias_field(source, live), channel=memory.bias_field(source, live, spatial=False),
                  different_pose=memory.bias_field(future, live))
    candidates = {k: memory.apply_bias(local, v) for k, v in fields.items()}
    median = np.median(live, axis=0)
    dynamic = np.max(abs(local.astype(float)-median), axis=-1) > 10
    dynamic = maximum_filter(dynamic, size=(1, 5, 5), mode="nearest")
    candidates.update(oracle_background=np.where(dynamic[..., None], local, match),
                      oracle_foreground=np.where(dynamic[..., None], match, local))
    return candidates, dynamic, {k: dict(bytes=v.nbytes, sha256=digest(v)) for k, v in fields.items()}


def metrics(reference: np.ndarray, test: np.ndarray, goal: np.ndarray) -> dict:
    """Separate distance to the matching frame from same-domain geometric change."""
    check(reference.shape == test.shape == goal.shape and reference.ndim == 2 and len(reference) > 1,
          "Different query and gallery")
    r, z, g = [x.astype(float) for x in (reference, test, goal)]
    pairs = render.retrieval(r, z)
    target = g-r
    residual = g-z
    mean = float(np.square(target).mean())
    check(mean > 0., "Target poses contain no motion")
    norm = np.linalg.norm(target, axis=1)*np.linalg.norm(residual, axis=1)
    valid = norm > 1.e-12
    cosine = (target*residual).sum(1)[valid]/norm[valid]
    centered = lambda x: x - np.mean(x, axis=0)
    # Relative distortion of the centered sample Gram matrix.
    a, b = centered(r), centered(z)
    gram = a@a.T
    err = np.linalg.norm(gram-b@b.T)
    other = np.square(z-g).mean(1)
    return dict(strict_top1=pairs["strict_top1"], n=len(g), mse=pairs["mse"],
                strict_initial_vs_goal=int((np.array(pairs["per_slot_mse"]) < other).sum()),
                relative_mse=pairs["mse"]/mean, movement_cosine=float(cosine.mean()) if valid.any() else None,
                valid_directions=int(valid.sum()), mean_error_squared=float(np.square((r-z).mean(0)).mean()),
                gram_relative=float(err/np.linalg.norm(gram)) if gram.any() else None,
                spectrum=spectrum(z), mse_by_source=pairs["per_slot_mse"],
                nearest_other_by_source=pairs["nearest_other_mse"])


@torch.inference_mode()
def evaluate(cfg, evaluator, seed: int, calibration: tuple, test: tuple, images: dict) -> dict:
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    policy = checkpoint(HOME, "reacher", seed)
    model = swm.wm.utils.load_pretrained(policy).requires_grad_(False).eval().to("cuda")
    preproc = swm.policy.BasePolicy(transform={"pixels": evaluator.img_transform(cfg)})

    def encode(views):
        outputs = []
        for j in range(0, len(views), 16):
            pixel = preproc._prepare_info({"pixels": views[j:j+16, None]})["pixels"].to("cuda")
            with sdpa_kernel_context("math"):
                outputs.append(model.encode({"pixels": pixel})["emb"][:, -1].cpu().numpy())
        return np.vstack(outputs).astype(float)

    r, x, goal = map(encode, test)
    c, v = map(encode, calibration[:2])
    data = dict(local=metrics(r, x, goal))
    for name, adapted in images.items():
        data[name] = metrics(r, encode(adapted), goal)
    for name, version in memory.view_maps(c, v).items():
        z = version.apply(x)
        err = np.max(abs(version.rotation.T @ version.rotation-np.eye(x.shape[1])))
        diff = lambda a: np.linalg.norm(a[:, None]-a[None, :], axis=-1)
        change = np.max(abs(diff(z)-diff(x)))
        check(err < 1.e-11 and change < 1.e-10, "View map changed sample distances")
        data[name] = dict(metrics(r, z, goal), max_distance_error=float(change), max_gram_error=float(err),
                          bytes=version.state_bytes())
    return dict(weight=sha256_file(HOME/"checkpoints"/policy), calibration=dict(gap=metrics(c, v, encode(calibration[2]))),
                reference=spectrum(r), goal_mse=float(np.square(r-goal).mean()), methods=data)


def collect() -> dict:
    gpu = bind_gpu()
    import eval as evaluator
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    check(Path(evaluator.__file__).resolve() == REFERENCE/"eval.py", "Wrong reference")
    with initialize_config_dir(version_base=None, config_dir=str(REFERENCE/"config/eval")):
        cfg = compose(config_name="reacher", overrides=[f"cache_dir={HOME}", "eval.num_eval=16"])
    cfg.world.max_episode_steps = 100
    dataset = evaluator.get_dataset(cfg, cfg.eval.dataset_name)
    support, query, facts = split(np.asarray(dataset.lengths))
    setup = OmegaConf.to_container(cfg.eval.callables, resolve=True)
    calibration = capture(cfg, dataset, support, setup)
    initial = render.view_gap(*calibration[:2])
    check(initial == read(SUPPORT)["pixels"], "Different development images")
    chunks = [capture(cfg, dataset, query[i:i+16], setup) for i in range(0, 64, 16)]
    test = tuple(np.concatenate(z) for z in zip(*chunks, strict=True))
    controls, dynamic, offsets = corrections(calibration, *test[:2])
    pixels = {k: render.view_gap(test[0], x) for k, x in dict(local=test[1], **controls).items()}
    scores = {str(s): evaluate(cfg, evaluator, s, calibration, test, controls) for s in TRAINING_SEEDS}
    paths = (Path(__file__), Path(render.__file__), Path(memory.__file__), PROTOCOL, SUPPORT)
    return dict(scope="reacher_development_rendering_no_actions", sources=facts,
                dependencies={p.name: sha256_file(p) for p in paths}, gpu=gpu, renderer=render.gl_info(),
                calibration=support, held_out_starts=query, exact_pose_checks=80, invisible_marker_checks=80,
                foreground_fraction=float(dynamic.mean()), fields=offsets, pixels=pixels, scores=scores)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = collect()
    if OUTPUT.exists() or args.verify:
        check(read(OUTPUT) == data, "Different view diagnostics")
    else:
        write_json(OUTPUT, data)
    print("pixel MAE", {k: round(m["mae"], 4) for k, m in data["pixels"].items()})
    for s, r in data["scores"].items():
        for k, m in r["methods"].items():
            print(s, k, m["strict_top1"], m["strict_initial_vs_goal"], round(m["relative_mse"], 5),
                  round(m["movement_cosine"], 4), round(m["spectrum"]["rank"], 2))


if __name__ == "__main__":
    main()
