"""PiPER dual contact-driven L/R restoration in MuJoCo.

The middle slice is held by a narrow post. Only the opposing outer slices
can rotate, each on an unpowered bearing. The arm pedestals are spread on
the same rail to approach the bearings coaxially. This fixture is a
two-face manipulation test, not an arbitrary Rubik's Cube solver.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

ASSETS = Path(__file__).resolve().parents[2] / ".external/jepa-study/letters/act-8533bf3"
CENTER = np.array([0., .12, .32])
PITCH = .024
BLACK = ".028 .032 .04 1"
PALETTE = ((".98 .27 .015 1", ".88 .025 .026 1"),
           (".015 .64 .28 1", ".025 .19 .98 1"),
           (".995 .78 .018 1", ".985 .99 .99 1"))


def _vector(v: np.ndarray) -> str:
    return " ".join(map(str, v))


def _box(node, xyz, half, rgba, **attrs):
    ET.SubElement(node, "geom", type="box", pos=_vector(xyz), size=_vector(half),
                  rgba=rgba, **attrs)


def make_model(assets: Path = ASSETS) -> mj.MjModel:
    """Reuse the pinned arm and gripper models, widening the rail to 98 cm spacing."""
    root = ET.parse(assets / "sim/jepa.xml").getroot()
    root.set("model", "dual-turn")
    root.find("compiler").set("meshdir", str((assets / "sim/lod").resolve()))
    world = root.find("worldbody")
    for name in "JEPA":
        world.remove(world.find(f"body[@name='{name}']"))
    world.find("geom[@name='rail']").set("size", ".563 .066 .003")
    for side, sign in zip("LR", (-1, 1)):
        world.find(f"body[@name='{side}base']").set("pos", f"{.49 * sign} -.254 .012")
    for g in world.findall("geom[@type='cylinder']"):
        pos = np.fromstring(g.get("pos"), sep=" ")
        if abs(pos[0]) > .19:
            pos[0] += np.sign(pos[0]) * .244
            g.set("pos", _vector(pos))
    # The original backdrop is a non-contact visual. Extend it for the wide view.
    world.find("geom[@name='backdrop']").set("size", "3 .02 3")
    mount = ET.SubElement(world, "body", name="mount", pos=_vector(CENTER))
    _box(mount, (0, 0, -.314), (.076, .064, .006), ".12 .15 .20 1")
    _box(mount, (0, 0, -.172), (.0085, .011, .136), ".36 .40 .44 1")
    for i in (-1, 0, 1):
        slice_ = mount
        side = "L" if i < 0 else "R"
        if i:
            slice_ = ET.SubElement(mount, "body", name=side+"slice", pos=f"{i*PITCH} 0 0")
            ET.SubElement(slice_, "joint", name=side+"turn", axis="1 0 0",
                          damping=".0025", frictionloss=".0007")
        _box(slice_, (0, 0, 0), (.0119, .036, .036), BLACK, mass=".04",
             name=side+"face" if i else "middle")
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                for axis, sign in enumerate((i, j, k)):
                    if not sign:
                        continue
                    sticker = np.array([0, j, k]) * PITCH
                    sticker[axis] += sign * PITCH * .5
                    half = np.full(3, .0109)
                    half[axis] = .00014
                    _box(slice_, sticker, half, PALETTE[axis][int(sign > 0)],
                         contype="0", conaffinity="0", density="0")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if (model.nu, model.nq, model.neq, model.nmocap) != (16, 18, 0, 0):
        raise ValueError("Expected PiPER and two free hinges")
    return model


def _approach(m: mj.MjModel, i: int, offset: float) -> np.ndarray:
    """Solve the five arm joints, reserving axial roll for in-hand face turns."""
    d = mj.MjData(m)
    side, sign = "LR"[i], 1 - 2 * i
    goal = CENTER - np.array([offset * sign, 0., 0.])

    def residual(q):
        d.qpos[8*i:8*i+5] = q
        mj.mj_fwdPosition(m, d)
        site = d.site(side)
        return np.r_[site.xpos - goal, site.xmat.reshape(3, 3)[:, 2] - [sign, 0, 0]]

    q = least_squares(residual, [-.5*sign, 2.1, -1.8, -1.65*sign, 1.1],
                      bounds=m.jnt_range[:5].T, gtol=1e-12)
    if np.linalg.norm(residual(q.x)) > 1e-8:
        raise RuntimeError("Unreachable grip")
    # Align the jaws to +Y, modulo the square cross section.
    y = d.site(side).xmat.reshape(3, 3)[:, 1]
    roll = -np.arctan2(y[2], y[1])*sign
    return np.r_[q.x, (roll + np.pi / 4) % (np.pi / 2) - np.pi / 4, .044, .044]


def _wrap(value):
    return (value + np.pi) % (2 * np.pi) - np.pi


class CubeRig:
    """Each run uses fresh MjData. Only the reset can write physics positions."""

    def __init__(self, assets: Path = ASSETS):
        self.model = make_model(assets)
        self.contact_ids = {tuple(sorted((self.model.geom(side+finger).id,
                                          self.model.geom(side+"face").id))): 1 << j
                            for j, (side, finger) in enumerate(("La", "Lb", "Ra", "Rb"))}
        self.away = np.stack([_approach(self.model, i, .099) for i in (0, 1)])
        self.close = np.stack([_approach(self.model, i, PITCH) for i in (0, 1)])

    def run(self, initial_deg: float | tuple[float, float],
            turn: Callable[[float], float] | None = None,
            record: Callable[[np.ndarray], None] | None = None) -> dict:
        """Input yaw(s) in degrees. Callback maps observed radians to relative radians.

        The protractor reading is a privileged state observation. Grip alignment
        uses only geometry modulo 90 degrees. A disabled decision cannot turn
        the cube via this alignment. No feedback correction after the command.
        """
        initial = np.asarray(initial_deg, dtype=float)
        if initial.ndim == 0:
            initial = np.array([0., float(initial)])
        if initial.shape != (2,) or not np.isfinite(initial).all():
            raise ValueError("Expected finite L/R angle pair")
        m = self.model
        d = mj.MjData(m)
        current = self.away.copy()
        d.qpos[:16] = d.ctrl[:] = current.ravel()
        d.qpos[16:] = np.deg2rad(initial)
        mj.mj_forward(m, d)
        measured = d.qpos[16:].copy()
        command = np.array([float(turn(float(a))) for a in measured]) if turn else -measured
        if not np.isfinite(command).all():
            raise ValueError("Non-finite command")
        command = np.clip(command, -np.pi, np.pi)
        align = self.close.copy()
        for i, sign in enumerate([1, -1]):
            start = align[i, 5] + sign * measured[i]
            choices = start + np.arange(-6, 7) * np.pi/2
            align[i, 5] = min(choices, key=lambda v: max(abs(v), abs(v + sign*command[i])))
        grip = align.copy()
        grip[:, 6:] = .031
        rotate = grip.copy()
        rotate[:, 5] += np.array([1, -1]) * command
        release = rotate.copy()
        release[:, 6:] = .044
        poised, retreat = self.away.copy(), self.away.copy()
        poised[:, 5], retreat[:, 5] = align[:, 5], release[:, 5]
        bilateral = np.zeros(2, dtype=int)
        movement = np.zeros(2)
        previous = d.qpos[16:].copy()
        peak = 0.
        collisions = set()
        settled = []
        index = 0
        trace = [d.qpos.copy()] if record else None
        for target, count in ((current, 20), (poised, 28), (align, 24),
                              (grip, 10), (rotate, 64), (rotate, 10),
                              (release, 10), (retreat, 24), (self.away, 28),
                              (self.away, 22)):
            for f in np.arange(1, count+1)/count:
                q = current + (.5-.5*np.cos(np.pi*f))*(target-current)
                origin = d.ctrl.copy()
                change = np.clip(q.ravel().clip(*m.actuator_ctrlrange.T)-origin, -.22, .22)
                for j in range(1, 6):
                    d.ctrl[:] = origin + j*(change/5)
                    mj.mj_step(m, d, nstep=4)
                    index += 1
                    if record and index < 1200 and index % 4 == 0:
                        trace.append(d.qpos.copy())
                    peak = max(peak, float(np.abs(d.qvel).max()))
                    touches = 0
                    for a, b in d.contact.geom:
                        bit = self.contact_ids.get((min(a, b), max(a, b)))
                        if bit:
                            touches |= bit
                        else:
                            collisions.add(tuple(sorted((m.geom(a).name, m.geom(b).name))))
                    for i, both in enumerate((3, 12)):
                        if touches & both == both:
                            bilateral[i] += 1
                            movement[i] += d.qpos[16+i] - previous[i]
                    previous[:] = d.qpos[16:]
                settled.append(np.abs(_wrap(d.qpos[16:])).max())
            current = target.copy()
        if record:
            record(np.stack(trace))
        error = np.rad2deg(np.abs(_wrap(d.qpos[16:])))
        valid = (peak < 50. and not collisions and bilateral.min() > 100
                 and np.isclose(d.time, 12) and np.isfinite(d.qpos).all()
                 and not d.warning.number.any())
        return dict(initial_deg=initial.tolist(), command_deg=np.rad2deg(command).tolist(),
                    final_deg=np.rad2deg(d.qpos[16:]).tolist(), error_deg=error.tolist(),
                    signed_final_yaws=_wrap(d.qpos[16:]).tolist(),
                    contact_turn_deg=np.rad2deg(movement).tolist(),
                    bilateral_ticks=bilateral.tolist(), unexpected=sorted(collisions),
                    peak_speed=peak, seconds=round(d.time, 3),
                    success=bool(valid and max(settled[-20:]) < np.deg2rad(5)),
                    success_10deg=bool(valid and max(settled[-20:]) < np.deg2rad(10)))


def run(initial_deg: float | tuple[float, float],
        turn: Callable[[float], float] | None = None,
        record: Callable[[np.ndarray], None] | None = None) -> dict:
    """Run the shared one-axis decision on each opposing face."""
    return CubeRig().run(initial_deg, turn, record)
