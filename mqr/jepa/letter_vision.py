"""RGB-D to metric SE(2) using known glyph shapes and ideal hand-eye calibration."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.optimize import least_squares

from .letter_scene import LETTERS, RGBD


def rotation(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def colors(frame: RGBD) -> tuple[np.ndarray, ...]:
    """Split by pigment. Geometry and occlusion are estimated using optical Z."""
    r, g, b = frame.color.astype(np.int16).transpose(2, 0, 1)
    return ((b - r > 50) & (b - g > 16), (g - r > 60) & (g - b > 25),
            (r - b > 65) & (r - g > 72), (r - b > 78) & (g - b > 60))


@dataclass(frozen=True)
class Sighting:
    pose: np.ndarray
    pixels: int
    support: float
    fit_mm: float


class Glyph:
    """Union of rectangles in the known object coordinate system, in metres."""

    def __init__(self, body: ElementTree.Element):
        def numbers(e, key: str) -> np.ndarray:
            return np.fromstring(e.get(key), sep=" ")
        boxes = body.findall("geom")
        self.pos = np.stack([numbers(g, "pos")[:2] for g in boxes])
        self.half = np.stack([numbers(g, "size")[:2] for g in boxes])
        quats = np.stack([numbers(g, "quat") for g in boxes])
        self.rot = np.stack([rotation(t) for t in 2 * np.arctan2(quats[:, 3], quats[:, 0])])
        grid = np.mgrid[-168:169, -168:169].reshape(2, -1).T * .00025
        points = grid[self.distance(grid) <= 0]
        self.area = len(points) * .00025 ** 2
        self.centre = points.mean(0)
        self.angle = self.axis(points - self.centre, np.ones(len(points)))

    @staticmethod
    def axis(xy: np.ndarray, w: np.ndarray) -> float:
        return float(np.angle(((xy[:, 0] + 1j * xy[:, 1]) ** 2) @ w) / 2)

    def distance(self, local: np.ndarray) -> np.ndarray:
        q = (local[None] - self.pos[:, None]) @ self.rot
        return (np.abs(q) - self.half[:, None]).max(-1).min(0)

    def locate(self, frame: RGBD, color: np.ndarray, prior: np.ndarray | None = None) -> Sighting | None:
        """Use depth-filtered top pixels, then align visible edges to the printed shape.

        The optional prior comes from the head before wrist descent. A large
        residual or missing outline is returned as a failed observation.
        """
        y, x = np.nonzero(color)
        cloud = frame.xyz(y, x)
        top = np.abs(cloud[:, 2] - .024) < .0007
        y, x, xy = y[top], x[top], cloud[top, :2]
        if len(x) < 55:
            return None
        mask = np.zeros_like(color)
        mask[y, x] = True
        # Local area element for an oblique pinhole view of a horizontal plane.
        area = frame.depth[y, x].astype(float) ** 3 / (frame.focal ** 2 * (frame.position[2] - .024))
        support = float(area.sum() / self.area)
        if support < .28:
            return None
        centre = area @ xy / area.sum()
        yaw = (self.axis(xy - centre, area) - self.angle + np.pi / 2) % np.pi - np.pi / 2
        # The principal axis is unsigned. The shape distinguishes upside-down
        # releases during exploration, even at angles beyond ninety degrees.
        if prior is None:
            sample = (xy[::max(1, len(xy) // 400)] - centre) @ rotation(yaw)
            costs = [np.maximum(self.distance(self.centre + s * sample), 0.).mean()
                     for s in (1., -1.)]
            if costs[1] < costs[0]:
                yaw -= np.copysign(np.pi, yaw)
        pose = np.r_[centre - rotation(yaw) @ self.centre, yaw]
        if prior is not None and (support < .96 or np.linalg.norm(pose[:2] - prior[:2]) < .008):
            pose = prior.copy()
        # Estimate subpixel borders between adjacent image samples. Hand
        # occlusions are outliers in the robust fit, never perfect depth masks.
        h, w = mask.shape
        y1, x1 = np.nonzero(mask[1:, :] != mask[:-1, :])
        y2, x2 = np.nonzero(mask[:, 1:] != mask[:, :-1])
        u = np.r_[x1 + .5, x2 + 1.] - w / 2
        v = h / 2 - np.r_[y1 + 1., y2 + .5]
        rays = np.stack((u / frame.focal, v / frame.focal, -np.ones_like(v)), 1) @ frame.rotation.T
        edge = frame.position[:2] + rays[:, :2] * ((.024 - frame.position[2]) / rays[:, 2:3])
        edge = edge[::max(1, len(edge) // 450)]

        def objective(p: np.ndarray) -> np.ndarray:
            return self.distance((edge - p[:2]) @ rotation(p[2])) * 1000

        opt = least_squares(objective, pose, loss="soft_l1", f_scale=.42, max_nfev=14)
        residual = float(np.median(np.abs(opt.fun)))
        if residual > 1.2 or not np.isfinite(opt.x).all():
            return None
        return Sighting(opt.x, len(x), support, residual)


class Detector:
    """A head-wide pass or a wrist refinement, using RGBD alone at inference."""

    def __init__(self, xml: Path):
        tree = ElementTree.parse(xml)
        self.shapes = [Glyph(tree.find(f".//body[@name='{s}']")) for s in LETTERS]

    def overhead(self, frame: RGBD) -> list[Sighting | None]:
        return [shape.locate(frame, mask) for shape, mask in zip(self.shapes, colors(frame))]

    def wrist(self, frame: RGBD, i: int, head: Sighting) -> Sighting | None:
        return self.shapes[i].locate(frame, colors(frame)[i], prior=head.pose)
