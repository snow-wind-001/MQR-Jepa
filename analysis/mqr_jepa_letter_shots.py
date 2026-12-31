"""Render additional camera angles, decision data and the matched control comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import mujoco as mj
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.mqr_jepa_letter_replay import DEMO, profile, view
from experiments.mqr_jepa_letters import DEFAULT, OUTPUT, digest, verify
from mqr.jepa.letter_control import Arranger, Detector
from mqr.jepa.letter_predictor import load_planner, read_weights
from mqr.jepa.letter_scene import LetterScene
from mqr.jepa.letter_vision import Sighting


def save(path: Path, rgb: np.ndarray) -> None:
    opts = [cv2.IMWRITE_JPEG_QUALITY, 97] if path.suffix == ".jpg" else []
    if not cv2.imwrite(str(path), rgb[:, :, ::-1], opts):
        raise IOError(path)


def sources(assets: Path, folder: Path, cache: Path) -> None:
    """Use the same Mesa sensor backend as evaluation. Run the matched pair again."""
    scene = LetterScene(assets)
    detector = Detector(assets / "sim/jepa.xml")
    rows = json.loads((folder / "film_ring.json").read_text())["rows"]
    planner = read_weights(folder / "turn_ring.npz", "ring")
    x = torch.tensor([rows[DEMO]["moves"][0]["x"]])
    chosen, curve = planner.plan(x)
    if float(chosen[0]) != rows[DEMO]["moves"][0]["turn"]:
        raise ValueError("Inference did not reproduce the recorded action")
    np.save(cache / "cost.npy", curve[0].numpy())
    try:
        scene.reset("film", DEMO)
        poses = np.load(cache / f"poses_{DEMO}.npy")
        for i, (name, tick) in enumerate((("head", 17), ("Lwrist", 41), ("Rwrist", 176))):
            scene.data.qpos[:] = poses[5 * tick]
            mj.mj_fwdPosition(scene.model, scene.data)
            frame = scene.observe(name)
            move = rows[DEMO]["moves"][int(i == 2)]
            letter = "JEPA".index(move["letter"])
            if not i:
                seen = detector.overhead(frame)[letter]
            else:
                seen = detector.wrist(frame, letter, Sighting(np.array(move["head"]), 0, 0., 0.))
            if not np.allclose(seen.pose, move["wrist" if i else "head"], rtol=0, atol=1e-9):
                raise ValueError(f"{name} disagrees with policy")
            save(cache / f"{name}.png", frame.color)
            near, far = (.44, .77) if i == 0 else (.075, .22)
            z = np.uint8(np.clip((far - frame.depth) / (far - near), 0, 1) * 255)
            save(cache / f"{name}_depth.png", cv2.applyColorMap(z, cv2.COLORMAP_VIRIDIS)[:, :, ::-1])
        for mode in ("ring", "clear"):
            reference = json.loads((folder / f"test_{mode}.json").read_text())["rows"][0]
            q = scene.reset("test", 0)
            commands = []
            def step(a: np.ndarray) -> None:
                scene.advance(a)
                commands.append(scene.data.ctrl.copy())
            ctrl = Arranger(detector, load_planner(folder, mode), scene.observe, step, q)
            ctrl.run()
            while scene.steps < scene.horizon:
                step(ctrl.q.ravel())
            if digest(commands) != reference["applied_sha256"] or scene.measure() != reference["final"]:
                raise ValueError("Control comparison did not reproduce")
            np.save(cache / f"pair_{mode}.npy", scene.data.qpos)
            print("Verified", mode, "test 0", flush=True)
    finally:
        scene.close()


def shots(assets: Path, cache: Path) -> None:
    scene = LetterScene(assets)
    m = scene.model
    d = mj.MjData(m)
    profile(m, 1920, 1080)
    poses = np.load(cache / f"poses_{DEMO}.npy")
    with mj.Renderer(m, height=1080, width=1920) as r:
        def render(qpos: np.ndarray, name: str, camera: mj.MjvCamera) -> None:
            d.qpos[:] = qpos
            mj.mj_fwdPosition(m, d)
            r.update_scene(d, camera=camera)
            save(cache / name, r.render())
        # Follow A at 1x, from pre-grasp to release. Look-at filtering changes
        # only the display camera and never changes the simulated positions.
        for k in range(120):
            t = 200 + 4 * k
            u = k / 119
            x, y, z = poses[t - 4:t + 5, 37:40].mean(0)
            camera = view(m, 84. + 11. * u, -34 + 12 * np.sin(np.pi * u) - 8 * u,
                          .205, x, y, .027 + .60 * z, 45 + 3 * u)
            render(poses[t], f"macro_{k:03d}.jpg", camera)
        for key, pose in (("start", poses[85]), ("end", poses[-1])):
            render(pose, f"{key}.png", view(m, 90, -76.5, 1.18, 0., -.048, .08, 32))
        for key, pose in (("line", poses[-1]), ("ring", np.load(cache / "pair_ring.npy")),
                          ("clear", np.load(cache / "pair_clear.npy"))):
            render(pose, f"{key}.png", view(m, 90, -89.95, .53, .0, -.092, .024, 27.5))
        for k in range(100):
            t = k / 99
            camera = view(m, 78. + 12. * t, -68. - 14. * t, .405 + .01 * t,
                          .0, -.092, .015, 34. - t)
            render(poses[-1], f"goal_{k:03d}.jpg", camera)
        for k in range(120):
            t = 150 + 3 * k
            x, y, z = poses[t, 37:40]
            camera = view(m, 50 - 6 * k / 119, -33, .216, x, y, .026 + .55 * z, 48)
            render(poses[t], f"decision_{k:03d}.jpg", camera)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=DEFAULT)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stage", choices=("sources", "shots"), required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if args.stage == "sources":
        sources(verify(args.assets), args.folder, args.cache)
    else:
        shots(verify(args.assets), args.cache)
