"""RGB-D check on the 15 two-face states and the existing +/-4 degree panel.

The unchanged 960x720 head camera sees part of the bottom sticker row.
The deployment weights were fitted on state angles. Here their input is a
colour and depth reading, with the same artificial +12 degree shift applied
only to the decision channel. Geometry and zero controls see the same view.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.mqr_jepa_bimanual_cube import EXACT, OUTPUT
from experiments.mqr_jepa_letter_assets import DEFAULT, verify
from mqr.jepa.bimanual_cube import CubeRig
from mqr.jepa.bimanual_cube_vision import execute, plan, read_bearings, sense
from mqr.jepa.bimanual_memory import replay_policy

DEPLOYMENT = OUTPUT.parent / "bimanual08/deployment.json"


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def evaluate(rig: CubeRig, checkpoint: dict) -> tuple[dict, list]:
    """Reuse each rendered view across all policies. No online updates here."""
    growth = replay_policy(checkpoint, "cube")
    shift = math.radians(checkpoint["bias_deg"]["cube"])
    policies = dict(growth_shift=growth, rigid_shift=lambda a: -_wrap(a+shift),
                    geometry=lambda a: -a, quarter_only=lambda a: -a, zero=lambda a: 0.)
    rng = np.random.default_rng(8027)
    jitter = (np.asarray(EXACT) + rng.uniform(-4, 4, (len(EXACT), 2)) + 180) % 360 - 180
    panels, examples = {}, []
    with mj.Renderer(rig.model, height=720, width=960) as renderer:
        for name, pairs in (("exact", EXACT), ("jitter", jitter)):
            rows = []
            for i, pair in enumerate(pairs):
                frame = sense(rig, renderer, pair)
                obs = read_bearings(frame)
                if name == "jitter" and i in (5, 6, 10):
                    examples.append((frame, obs))
                # Prepare all requests before the first control or scoring call.
                requests = {}
                for mode, policy in policies.items():
                    used = obs
                    if mode == "quarter_only":
                        used = tuple(replace(v, angle=round(v.angle/(np.pi/2))*np.pi/2)
                                     for v in obs)
                    requests[mode], _ = plan(rig.away, rig.close, used, policy)
                runs = {k: execute(rig, pair, q) for k, q in requests.items()}
                angle = np.rad2deg([face.angle for face in obs])
                error = np.abs((angle - pair + 180) % 360 - 180)
                rows.append(dict(index=i, colors=[v.color for v in obs],
                                 observed_pixels=[v.pixels for v in obs],
                                 read_error_deg=error.tolist(), runs=runs))
            scores = {}
            for mode in policies:
                records = [row["runs"][mode] for row in rows]
                errors = [r["error_deg"] for r in records]
                scores[mode] = dict(passed=sum(r["success"] for r in records),
                                    total=len(records), mae_deg=float(np.mean(errors)),
                                    max_deg=float(np.max(errors)),
                                    unexpected_samples=sum(r["unexpected"] for r in records))
            readings = [row["read_error_deg"] for row in rows]
            panels[name] = dict(read_mae_deg=float(np.mean(readings)),
                                read_max_deg=float(np.max(readings)), scores=scores, rows=rows)
            print(name, scores, flush=True)
    report = dict(task="fixed middle, two passive opposing faces",
                  sensor="unchanged head RGB-D at 960x720 before grasp, partial bottom sticker row",
                  calibration="known camera, cube centre, axle direction, spacing and colours",
                  truth_use="initialise and score only, precompute all requests from RGB-D",
                  shift_decision_only_deg=checkpoint["bias_deg"]["cube"],
                  growth_shift="deployed state-trained growth correction on shifted visual reading",
                  rigid_shift="same injected offset without learned correction",
                  geometry="negative unshifted visual reading",
                  quarter_only="unshifted geometry, quantised to 90 deg after depth-based patch selection",
                  zero="full visual prealignment, zero roll", simulator=mj.__version__,
                  jitter="seed 8027, independent uniform +/-4 deg, same order as cube08/results.json",
                  panels=panels)
    return report, examples


def draw(path: Path, examples: list) -> None:
    """Annotate real sensor crops, without substituting a spectator view."""
    from PIL import Image, ImageDraw, ImageFont

    regular = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    face = lambda size: ImageFont.truetype(regular, size, index=2)
    card = Image.new("RGB", (1440, 825), "#101d2a")
    ink = ImageDraw.Draw(card)
    white, muted, aqua = "#f7fbfe", "#b8c9d9", "#5ce7d4"
    ink.text((48, 32), "双臂魔方实验   /   从头顶相机读取两个转角", font=face(38), fill=white)
    ink.text((48, 105), "颜色区分四个方向，深度平面斜率估计细微偏角。左右手以各自的视觉估计对齐夹爪。",
             font=face(25), fill=muted)
    origin = Image.fromarray(examples[0][0].color)
    card.paste(origin.resize((608, 456), Image.Resampling.LANCZOS), (48, 187))
    ink.rectangle((288, 187, 416, 213), outline=aqua, width=3)
    ink.text((48, 665), "原始画面缩略图   /   960 × 720", font=face(24), fill=white)
    ink.text((48, 710), "仅画面最上沿可见最下排贴纸。", font=face(22), fill=muted)
    for n, (frame, obs) in enumerate(examples):
        top = 187 + n*193
        crop = Image.fromarray(frame.color).crop((380, 0, 580, 40))
        card.paste(crop.resize((640, 128), Image.Resampling.NEAREST), (741, top))
        for reading in obs:
            x0, y0, x1, y1 = reading.box
            ink.rectangle((741+(x0-380)*3.2, top+y0*3.2, 741+(x1-379)*3.2, top+(y1+1)*3.2),
                          outline=aqua, width=3)
        a, b = np.rad2deg([v.angle for v in obs])
        ink.text((741, top+132), f"左面  {a:+.2f}°                    右面  {b:+.2f}°",
                 font=face(24), fill=white)
    ink.text((48, 772), "MuJoCo 仿真    /    三个扰动初态的图像裁剪    /    固定中层与相机标定    /    两个相对面",
             font=face(20), fill=aqua)
    card.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=DEFAULT)
    parser.add_argument("--checkpoint", type=Path, default=DEPLOYMENT)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--figure", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    report, examples = evaluate(CubeRig(verify(args.assets)), json.loads(args.checkpoint.read_text()))
    path = args.folder / "vision.json"
    if args.verify:
        if json.loads(path.read_text()) != report:
            raise ValueError("Visual replay differs, check simulator and graphics backend")
    else:
        args.folder.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    if args.figure:
        draw(args.folder / "vision.png", examples)


if __name__ == "__main__":
    main()
