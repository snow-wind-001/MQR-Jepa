"""Two PiPER arms transport one freely moving wooden dowel in MuJoCo.

The planner observes a calibrated overhead RGB-D frame, not simulator poses.
The only learned decision port is a post-lift relative yaw (radians).
Lengths in metres unless explicitly labelled. No external force or grasp weld.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .letter_control import arm_pose, park
from .letter_scene import RGBD

ASSETS = Path(__file__).resolve().parents[2] / ".external/jepa-study/letters/act-8533bf3"
RADIUS, LENGTH, GRIP = .014, .39, .149
TARGET = np.array([0., -.107, RADIUS])
COMMANDS = 200


def spawn(seed: int) -> np.ndarray:
    """Return random planar midpoint and yaw for reset only."""
    rng = np.random.default_rng([35819, seed])
    return rng.uniform([-.041, .019, -.48], [.041, .077, .48])


def make_model(assets: Path = ASSETS) -> mj.MjModel:
    """Keep the original arms, sensors, contact materials and 16 actuators."""
    root = ET.parse(assets / "sim/jepa.xml").getroot()
    root.find("compiler").set("meshdir", str((assets / "sim/lod").resolve()))
    world = root.find("worldbody")
    for name in "JEPA":
        world.remove(world.find(f"body[@name='{name}']"))
    for x, y, w, h in [(0, .020, .208, .002), (0, -.020, .208, .002),
                       (-.206, 0, .002, .021), (.206, 0, .002, .021),
                       (0, 0, .012, .001)]:
        ET.SubElement(world, "geom", type="box", pos=f"{x} {TARGET[1]+y} .00014",
                      size=f"{w} {h} .0001", rgba=".018 .52 .55 1",
                      contype="0", conaffinity="0", density="0")
    rod = ET.SubElement(world, "body", name="dowel")
    ET.SubElement(rod, "freejoint", name="wood")
    ET.SubElement(rod, "geom", type="cylinder", name="wood", size=f"{RADIUS} {LENGTH/2}",
                  quat="1 0 1 0", density="560", rgba=".86 .46 .16 1", condim="6",
                  friction=".56 .001 .00045")
    # Decorative bands have no mass or collision. The cylinder carries the full load.
    for x in (-.184, -.176, .176, .184):
        ET.SubElement(rod, "geom", type="cylinder", pos=f"{x} 0 0", size=".01412 .002",
                      quat="1 0 1 0", rgba=".29 .118 .04 1",
                      contype="0", conaffinity="0", density="0")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if (model.nq, model.nu, model.neq, model.nmocap) != (23, 16, 0, 0):
        raise ValueError("Expected one free object and two PiPER arms")
    model.vis.quality.offsamples = 0
    return model


def locate(frame: RGBD) -> np.ndarray:
    """Fit a horizontal cylinder of known radius using visible RGB-D surface points."""
    r, g, b = frame.color.astype(float).transpose(2, 0, 1)
    y, x = np.where((r > 1.33 * g) & (g > 1.5 * b) & (r > 60))
    points = frame.xyz(y, x)
    high = points[(points[:, 2] > RADIUS * 1.55) & (points[:, 2] < RADIUS * 2.05)]
    if len(high) < 120:
        raise ValueError("Insufficient visible wood pixels")
    _, axes = np.linalg.eigh(np.cov(high[:, :2].T))
    axis = axes[:, 1] * np.sign(axes[0, 1])
    normal = np.array([-axis[1], axis[0]])
    length = high[:, :2] @ axis
    width = high[:, :2] @ normal
    # Remove perspective bias using the known circular cross section.
    mid = np.median(width)
    for _ in range(3):
        err = (width - mid) ** 2 + (high[:, 2] - RADIUS) ** 2 - RADIUS ** 2
        grad = -2 * (width - mid)
        mid -= np.dot(err, grad) / np.dot(grad, grad)
    xy = (length.min() + length.max()) / 2 * axis + mid * normal
    return np.r_[xy, np.arctan2(axis[1], axis[0])]


def overhead(m: mj.MjModel, d: mj.MjData) -> RGBD:
    """An RGB and depth exposure of the same pose through the public head camera."""
    with mj.Renderer(m, height=480, width=640) as renderer:
        renderer.update_scene(d, camera="head")
        renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy()
    i = m.camera("head").id
    focal = 240. / np.tan(np.deg2rad(m.cam_fovy[i]) / 2)
    return RGBD(rgb, depth, d.cam_xpos[i].copy(), d.cam_xmat[i].reshape(3, 3).copy(), focal)


def carry(pose: np.ndarray) -> np.ndarray:
    """A rigid, symmetric Cartesian waypoint [x,y,yaw,z,half-gap] for both arms."""
    x, y, yaw, height, gap = pose
    offset = GRIP * np.array([np.cos(yaw), np.sin(yaw)])
    return np.concatenate([arm_pose(i, np.array([x, y]) + s * offset, height,
                                    yaw + s * np.pi / 2, gap)
                           for i, s in enumerate((-1, 1))])


def ramp(start: np.ndarray, end: np.ndarray, count: int) -> np.ndarray:
    """Smooth endpoints with sinusoidal velocity."""
    f = .5 - .5 * np.cos(np.pi * np.arange(1, count + 1) / count)
    return start + f[:, None] * (end - start)


@lru_cache(maxsize=1)
def _model(assets: Path) -> mj.MjModel:
    return make_model(assets)


def run(seed: int, turn: Callable[[float], float] | None = None, *,
        assets: Path = ASSETS, trace: list[np.ndarray] | None = None,
        active: str = "LR") -> dict:
    """Run 10 s. Optional trace collects 250 solver states at 25 fps, for display only."""
    if active not in ("L", "R", "LR"):
        raise ValueError("Choose the left, right or both active arms")
    m = _model(assets)
    d = mj.MjData(m)
    start = spawn(seed)
    home = np.concatenate([park(i) for i in range(2)])
    d.qpos[:16] = d.ctrl[:] = home
    d.qpos[16:] = [*start[:2], RADIUS, np.cos(start[2]/2), 0, 0, np.sin(start[2]/2)]
    mj.mj_forward(m, d)
    initial = locate(overhead(m, d))
    pads = [m.geom(p).id for p in ("La", "Lb", "Ra", "Rb")]
    wood = m.geom("wood").id
    sides = np.array([{"L": 1, "R": 2}.get(m.body(int(i)).name[:1], 0)
                      for i in m.geom_bodyid])
    left, right, both, strikes = 0, 0, 0, 0
    peak, clearance, simultaneous = 0., 0., 0.
    controls, check = [], []
    steps = 0

    def advance(command: np.ndarray) -> None:
        nonlocal left, right, both, strikes, peak, clearance, simultaneous, steps
        if active != "LR":
            # Single-arm ablation holds the other robot at its home command.
            blocked = slice(8, 16) if active == "L" else slice(0, 8)
            command = command.copy()
            command[blocked] = home[blocked]
        origin = d.ctrl.copy()
        limited = np.clip(command, *m.actuator_ctrlrange.T)
        delta = np.clip(limited-origin, -.22, .22) / 5
        for j in range(1, 6):
            d.ctrl[:] = origin + j * delta
            mj.mj_step(m, d, nstep=4)
            steps += 1
            if trace is not None and steps % 4 == 0:
                trace.append(d.qpos.copy())
        mj.mj_fwdPosition(m, d)
        controls.append(d.ctrl.copy())
        peak = max(peak, float(abs(d.qvel).max()))
        obj = d.body("dowel")
        lift = float(obj.xpos[2] - RADIUS)
        clearance = max(clearance, lift)
        a, b = d.contact.geom.T
        touches = set(a[b == wood]) | set(b[a == wood])
        strikes += int(np.any(sides[a] * sides[b] == 2))
        l, r = set(pads[:2]) <= touches, set(pads[2:]) <= touches
        left += l
        right += r
        both += l and r
        if l and r:
            simultaneous = max(simultaneous, lift)
        if len(controls) > COMMANDS - 10:
            err = np.linalg.norm(obj.xpos - TARGET) * 1000.
            angle = abs(np.rad2deg(np.arctan2(obj.xmat[3], obj.xmat[0])))
            check.append((float(err), float(angle), not bool(touches & set(pads))))

    approach = np.r_[initial, .078, .024]
    grip = np.r_[initial, RADIUS, .008]
    lift = np.r_[initial, .095, .008]
    for q in ramp(home, carry(approach), 30):
        advance(q)

    def move(a: np.ndarray, b: np.ndarray, count: int) -> None:
        for p in ramp(a, b, count):
            advance(carry(p))

    down = np.r_[initial, RADIUS, .024]
    move(approach, down, 18)
    move(down, grip, 10)
    move(grip, lift, 23)
    given = float(initial[2])
    request = -given if turn is None else float(turn(given))
    if not np.isfinite(request):
        raise ValueError("Nonfinite turn")
    applied = float(np.clip(request, -.65, .65))
    end = np.r_[TARGET[:2], given + applied]
    transit = np.r_[end, .095, .008]
    place = np.r_[end, RADIUS + .001, .008]
    opened = np.r_[end, RADIUS + .001, .024]
    back = np.r_[end, .078, .024]
    move(lift, transit, 36)
    move(transit, place, 21)
    move(place, opened, 10)
    move(opened, back, 12)
    for q in ramp(carry(back), home, 30):
        advance(q)
    for _ in range(10):
        advance(home)
    if len(controls) != COMMANDS or len(check) != 10:
        raise RuntimeError("Incomplete episode")
    unsafe = bool(peak > 50 or not np.isfinite(d.qpos).all() or any(w.number for w in d.warning))
    placed = (not unsafe and strikes == 0 and
              all(e < 5 and a < 3 and clear for e, a, clear in check))
    success = placed and simultaneous > .06 and both >= 40
    return dict(seed=int(seed), active=active, placed=placed, success=success,
                unsafe=unsafe, initial_yaw=given,
                initial_xy=initial[:2].tolist(), reset_xy_yaw=start.tolist(),
                requested=request, turn=applied, lift_mm=1000*clearance,
                dual_lift_mm=1000*simultaneous, pads_frames=[left, right, both],
                interarm_frames=strikes, peak_qvel=peak, position_error_mm=check[-1][0],
                yaw_error_deg=check[-1][1], final_xyz=d.body("dowel").xpos.tolist(),
                worst10_mm=max(x[0] for x in check), worst10_deg=max(x[1] for x in check),
                released=all(x[2] for x in check),
                signed_final_yaws=[float(np.arctan2(d.body("dowel").xmat[3], d.body("dowel").xmat[0]))],
                control_sha256=sha256(np.asarray(controls, dtype="<f8").tobytes()).hexdigest())
