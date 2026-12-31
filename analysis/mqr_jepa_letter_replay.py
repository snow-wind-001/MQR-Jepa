"""Replay the nine filmed episodes from commanded joints, never from edited poses.

Interval samples come directly from the 400 Hz solver, every four physics
steps. Render-only MjData objects cannot influence the simulator's next state.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.mqr_jepa_letters import DEFAULT, OUTPUT, digest, verify
from mqr.jepa.letter_scene import LETTERS, LetterScene, metrics, scatter

FPS = 25
DEMO = 4  # Fixed before evaluation. This is the reversed A P E J start.
GRID_FRAMES = 725


def replay(scene: LetterScene, folder: Path, row: dict) -> tuple[np.ndarray, dict]:
    """Reintegrate at 10 ms subdivisions. Verify actual actuator commands and result."""
    idx = row["index"]
    scene.reset("film", idx)
    m, d = scene.model, scene.data
    with np.load(folder / "replay" / f"ring_{idx:02d}.npz") as data:
        requested, applied, final = data["requested"], data["applied"], data["final"]
    if requested.shape != (scene.horizon, 16) or not np.isfinite(requested).all():
        raise ValueError("Incomplete actuator replay")
    if digest(requested) != row["requested_sha256"] or digest(applied) != row["applied_sha256"]:
        raise ValueError("Commands differ from scored run")
    if not np.array_equal(scatter("film", idx), np.asarray(row["initial"])):
        raise ValueError("Start mismatch")
    poses = [d.qpos.copy()]
    success, exact, peak_speed = True, True, 0.
    gripped, contact = np.zeros(4), 0
    for t, q in enumerate(requested):
        origin = d.ctrl.copy()
        limited = origin + np.clip(q.clip(*m.actuator_ctrlrange.T) - origin, -.22, .22)
        delta = (limited - origin) / 5
        for j in range(1, 6):
            d.ctrl[:] = origin + j * delta
            mj.mj_step(m, d, nstep=4)
            poses.append(d.qpos.copy())
        mj.mj_fwdPosition(m, d)
        if not np.array_equal(d.ctrl, applied[t]):
            raise ValueError(f"Actuator mismatch at command {t}")
        peak_speed = max(peak_speed, float(np.abs(d.qvel).max()))
        touched = {c: set() for c in LETTERS}
        for a, b in d.contact.geom:
            left = m.body(m.geom_bodyid[a]).name
            right = m.body(m.geom_bodyid[b]).name
            if left in touched:
                touched[left].add(m.geom(b).name)
            if right in touched:
                touched[right].add(m.geom(a).name)
        a, b = d.contact.geom.T
        contact += int(any(scene.arm[a] * scene.arm[b] == 2))
        for i, letter in enumerate(LETTERS):
            if any({arm + "a", arm + "b"} <= touched[letter] for arm in ("L", "R")):
                gripped[i] = max(gripped[i], d.body(letter).xpos[2])
        if t >= scene.horizon - 10:
            success &= scene.sim.reached("jepa", d, scene.goal)
            mat = d.xmat[scene.ids]
            angles = np.arctan2(mat[:, 3], mat[:, 0])
            last = metrics(d.xpos[scene.ids], angles, scene.goal)
            exact &= last["precise"]
    if not np.array_equal(final, d.qpos) or not np.isfinite(poses).all():
        raise ValueError("Final state mismatch")
    success = bool(success and peak_speed <= 50.)
    if (success != row["success"] or (success and exact) != row["precise"]
            or last != row["final"] or contact != row["interarm_frames"]
            or (gripped * 1000).tolist() != row["bilateral_z_mm"]):
        raise ValueError("Reintegrated trial disagrees with reported measurements")
    trace = np.stack(poses)
    return trace, dict(index=idx, commands=len(requested), trace_sha256=digest(trace),
                       passed=success, precise=exact and success, grips=(gripped > .032).tolist(),
                       pitch_mm=last["gaps_mm"], max_velocity=peak_speed)


def profile(m: mj.MjModel, width: int, height: int) -> None:
    """Presentation lighting, antialiasing and render buffer. No physics changes."""
    m.vis.quality.offsamples = 4
    m.vis.quality.shadowsize = 3072
    m.vis.global_.offwidth = width
    m.vis.global_.offheight = height
    m.vis.headlight.ambient[:] = [.425, .43, .45]
    m.vis.headlight.diffuse[:] = .22
    m.vis.headlight.specular[:] = .07
    m.light_diffuse[0] = [.22, .23, .25]
    m.light_diffuse[1] = [.27, .26, .24]
    m.light_specular[:] = .09
    m.geom("desk").rgba[:3] = [.925, .925, .915]
    m.light_dir[1] = [.2, .25, -1]
    m.light_pos[1] = [-.43, -.48, 1.85]


def view(m: mj.MjModel, az: float = 90., el: float = -76., distance: float = 1.22,
         x: float = 0., y: float = -.015, z: float = .07, fov: float = 27.5) -> mj.MjvCamera:
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.azimuth, camera.elevation = az, el
    camera.lookat[:] = [x, y, z]
    camera.distance = distance
    m.vis.global_.fovy = fov
    return camera


def render_grid(scene: LetterScene, cache: Path, indices: list[int]) -> None:
    """Render the nine screens at real speed, four 10 ms samples per frame."""
    import cv2
    cv2.setNumThreads(1)
    m = scene.model
    d = mj.MjData(m)
    profile(m, 960, 540)
    camera = view(m)
    with mj.Renderer(m, height=540, width=960) as renderer:
        for idx in indices:
            poses = np.load(cache / f"poses_{idx}.npy")
            dest = cache / f"camera_{idx}"
            dest.mkdir(exist_ok=True)
            for k in range(GRID_FRAMES):
                file = dest / f"{k:04d}.jpg"
                if file.exists() and cv2.imread(str(file)) is not None:
                    continue
                d.qpos[:] = poses[4 * k]
                mj.mj_fwdPosition(m, d)
                renderer.update_scene(d, camera=camera)
                pixels = renderer.render()
                if not cv2.imwrite(str(file), pixels[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 97]):
                    raise IOError(file)
            print("Camera", idx, "rendered", GRID_FRAMES, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=DEFAULT)
    p.add_argument("--folder", type=Path, default=OUTPUT)
    p.add_argument("--cache", type=Path)
    p.add_argument("--render", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.render and not args.cache:
        p.error("--render requires --cache")
    source = json.loads((args.folder / "film_ring.json").read_text())
    scene = LetterScene(verify(args.assets))
    rows = source["rows"]
    if [r["index"] for r in rows] != list(range(9)):
        raise ValueError("The film panel must contain exactly the first nine independent cases")
    report = []
    for row in rows:
        poses, measured = replay(scene, args.folder, row)
        if args.cache:
            args.cache.mkdir(parents=True, exist_ok=True)
            f = args.cache / f"poses_{row['index']}.npy"
            if f.exists() and not np.array_equal(np.load(f), poses):
                raise ValueError("Use a new cache directory for a changed run")
            np.save(f, poses)
        print(measured, flush=True)
        report.append(measured)
    path = args.folder / "replay_audit.json"
    if args.verify or path.exists():
        if json.loads(path.read_text()) != report:
            raise ValueError("Replay audit differs from existing file")
    else:
        path.write_text(json.dumps(report, indent=2, allow_nan=False))
    if args.render:
        render_grid(scene, args.cache, list(range(9)))


if __name__ == "__main__":
    main()
