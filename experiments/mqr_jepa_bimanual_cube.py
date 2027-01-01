"""Exhaust the 15 nontrivial L/R states of a PiPER two-bearing cube fixture.

The geometric policy receives initial bearing angles in radians. The zero-roll
control uses exactly the same arm/grasp interface. This panel does not train
a model. --learned separately replays the recorded growth-bank return block.
"""
from __future__ import annotations

import argparse
from itertools import product
import json
import math
from pathlib import Path
import subprocess
import sys

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.mqr_jepa_letter_assets import DEFAULT, verify
from experiments.mqr_jepa_letters import digest
from mqr.jepa.bimanual_cube import CENTER, CubeRig

OUTPUT = ROOT / "analysis/skill_checkpoints/cube08"
FILMED = [(-90, 180), (180, 90), (90, -90)]
EXACT = [pair for pair in product((0, -90, 90, 180), repeat=2) if pair != (0, 0)]


def evaluate(rig: CubeRig) -> dict:
    """Use discrete states and a separate continuous engineering tolerance check."""
    rng = np.random.default_rng(8027)
    jittered = (np.asarray(EXACT) + rng.uniform(-4, 4, (len(EXACT), 2)) + 180) % 360 - 180
    panels = {}
    for name, angles, turn in (("geometry", EXACT, None), ("zero_turn", EXACT, lambda a: 0.),
                               ("geometry_jitter", jittered, None)):
        rows = []
        for initial in angles:
            frames = []
            row = rig.run(initial, turn, frames.append)
            row["trace_sha256"] = digest(frames[0])
            rows.append(row)
        panels[name] = dict(passed=sum(row["success"] for row in rows),
                            total=len(rows), max_error_deg=max(max(row["error_deg"]) for row in rows),
                            mean_error_deg=float(np.mean([row["error_deg"] for row in rows])),
                            rows=rows)
    return dict(task="two passive coaxial outer slices, centre held on stand",
                observed="signed initial joint angles, state-based control",
                physics_hz=400, command_hz=20, contact_sample_hz=100,
                pass_rule="both <5 deg at final 20 control ticks, >100 bilateral ticks per face, "
                          "no unexpected sampled contacts, peak sampled speed <50, no solver warning",
                jitter="seed 8027, independent uniform +/-4 deg added to both bearings",
                simulator=mj.__version__, filmed_deg=[list(pair) for pair in FILMED], panels=panels)


def _camera(m: mj.MjModel, clip: int, frame: int) -> mj.MjvCamera:
    from analysis.mqr_jepa_letter_replay import view
    t = frame / 299.
    if not clip % 3 and frame < 51:
        return view(m, 109 + 5*t, -29, 1.49, 0, -.01, .292, 31)
    if clip % 3 == 2 and frame > 246:
        return view(m, 67, -27, 1.41, 0, -.01, .30, 31)
    # The wrist RGB-D housings rotate with the grippers. Views stay outside
    # the workpiece, looking down from the near side of the table.
    start, end, height, distance = ((113, 97, -26, .362), (65, 82, -19, .315),
                                    (96, 78, -43, .425))[clip % 3]
    return view(m, start+(end-start)*t, height-5*t, distance,
                *CENTER, fov=30)


def film(dest: Path, rig: CubeRig, traces: list[np.ndarray]) -> None:
    """Render each measured 12-second trial at real time, using separate MjData."""
    from analysis.mqr_jepa_letter_replay import profile

    if not traces or any(trace.shape != (300, 18) or not np.isfinite(trace).all()
                         for trace in traces):
        raise ValueError("Expected 300 measured 25 Hz frames per run")
    m = rig.model
    d = mj.MjData(m)
    profile(m, 1280, 720)
    m.vis.headlight.ambient[:] = .53
    m.geom("backdrop").rgba[:3] = [.39, .52, .61]
    m.light_diffuse[0] = [.37, .36, .32]
    m.light_diffuse[1] = [.29, .33, .35]
    dest.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", "1280x720", "-framerate", "25", "-i", "pipe:0", "-an",
               "-vcodec", "libx264", "-threads", "4", "-crf", "15", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(dest)]
    with mj.Renderer(m, height=720, width=1280) as renderer:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            for clip, trace in enumerate(traces):
                for frame, qpos in enumerate(trace):
                    d.qpos[:] = qpos
                    mj.mj_fwdPosition(m, d)
                    renderer.update_scene(d, camera=_camera(m, clip, frame))
                    proc.stdin.write(renderer.render().tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg encoding failed")


def replay_learned(rig: CubeRig, path: Path) -> tuple[dict, list[np.ndarray]]:
    """Recover the held-out return runs using only the recorded model and seeds."""
    from mqr.jepa.bimanual_memory import replay_policy

    checkpoint = json.loads(path.read_text())
    turn = replay_policy(checkpoint, "cube")
    bias = math.radians(checkpoint["bias_deg"]["cube"])
    reference = [None]*6
    if "blocks" in checkpoint:
        reference, = [b["rows"] for b in checkpoint["blocks"]
                      if b["phase"] == "return" and b["task"] == "cube"]
    rows, traces = [], []
    for i, ref in enumerate(reference):
        index = i+8300
        rng = np.random.default_rng([9871, index])
        angles = rng.choice([-180, -90, 90, 180], 2) + rng.uniform(-4, 4, 2)
        pair = (angles+180.) % 360. - 180.
        before = []

        def measured(yaw: float) -> float:
            action = turn(yaw)
            before.append([yaw+bias, action])
            return action

        row = rig.run(pair, measured, traces.append)
        observed = [x+[f] for x, f in zip(before, row["signed_final_yaws"], strict=True)]
        if ref is not None and (index != ref["index"] or row["success"] != ref["ok"]
                                or observed != ref["observations"]):
            raise ValueError(f"Growth-bank replay mismatch at {index}")
        rows.append(dict(index=index, success=row["success"], error_deg=row["error_deg"],
                         bilateral_ticks=row["bilateral_ticks"], peak_speed=row["peak_speed"],
                         unexpected=row["unexpected"], trace_sha256=digest(traces[-1]),
                         result_sha256=digest(np.asarray(observed))))
    if len(rows) != 6:
        raise ValueError("Incomplete return block")
    return dict(mode=checkpoint["mode"], phase="return", filmed_indices=list(range(8300, 8304)),
                bias_deg=checkpoint["bias_deg"]["cube"], passed=sum(r["success"] for r in rows),
                total=len(rows), rows=rows), traces[:4]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=DEFAULT)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--film", type=Path)
    parser.add_argument("--learned", action="store_true",
                        help="Replay and verify the growth model, film return cases 8300..8303")
    private = OUTPUT.parent / "bimanual08/grow_shift.json"
    parser.add_argument("--checkpoint", type=Path,
                        default=private if private.exists() else private.with_name("deployment.json"))
    args = parser.parse_args()
    rig = CubeRig(verify(args.assets))
    if args.learned:
        report, traces = replay_learned(rig, args.checkpoint)
        # A weights-only bundle must reproduce the score and both trace digests.
        # Never let a changed bundle silently replace its own reference.
        if "blocks" not in json.loads(args.checkpoint.read_text()):
            expected = json.loads((OUTPUT / "learned.json").read_text())
            if report != expected:
                raise ValueError("Weights-only replay disagrees with the held-out block")
    else:
        report = evaluate(rig)
    path = args.folder / ("learned.json" if args.learned else "results.json")
    if args.verify:
        if json.loads(path.read_text()) != report:
            raise ValueError("Cube simulation replay mismatch")
    else:
        args.folder.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    if args.learned:
        print(report["passed"], "/", report["total"], "verified growth-bank return cases")
        if args.film:
            film(args.film, rig, traces)
        return
    for name, values in report["panels"].items():
        print(name, {k: v for k, v in values.items() if k != "rows"}, flush=True)
    if args.film:
        traces = []
        for initial in FILMED:
            row = rig.run(initial, record=traces.append)
            row["trace_sha256"] = digest(traces[-1])
            if row != report["panels"]["geometry"]["rows"][EXACT.index(initial)]:
                raise ValueError("Filmed trajectory differs from scored trial")
        film(args.film, rig, traces)


if __name__ == "__main__":
    main()
