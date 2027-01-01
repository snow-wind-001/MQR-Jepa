"""Run the two-arm MuJoCo tower task, verify paired outcomes or film an episode."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mqr.jepa.bimanual_stack import ASSETS, GOAL, NAMES, Tower, build_model

PANEL = tuple(range(801, 825))
REPORT = ROOT / "analysis/skill_checkpoints/stack08/scores.json"
CHECKPOINT = ROOT / "analysis/skill_checkpoints/bimanual08/deployment.json"


def score(assets: Path) -> dict:
    """Match randomized initial poses and geometry across relative-turn interventions."""
    scene = Tower(assets)
    results = {}
    try:
        for tag, turn in (("geometry", lambda x: -x), ("no_turn", lambda x: 0.)):
            rows = [scene.execute(seed, turn) for seed in PANEL]
            summary = dict(
                episodes=len(rows),
                success=sum(r["success"] for r in rows),
                all_gripped=sum(min(r["lift_m"]) > .03 for r in rows),
                position_mm=float(np.mean([r["position_mm"] for r in rows])),
                yaw_deg=float(np.mean([r["yaw_deg"] for r in rows])),
                collision_frames=sum(r["interarm"] for r in rows),
                max_speed=max(r["peak_velocity"] for r in rows),
            )
            print(tag, summary, flush=True)
            results[tag] = dict(summary=summary, rows=rows)
    finally:
        scene.close()
    for a, b in zip(results["geometry"]["rows"], results["no_turn"]["rows"]):
        if a["initial"] != b["initial"] or a["angles"] != b["angles"]:
            raise ValueError("unpaired initialization or camera measurements")
    return dict(mujoco=mj.__version__, model_source_sha256=hashlib.sha256(
        (assets / "sim/jepa.xml").read_bytes()).hexdigest(), goal_m=GOAL.tolist(), arms=results)


def collect(folder: Path, assets: Path, learned: bool, checkpoint: Path) -> None:
    """Record solved physics states at 100 Hz. Display cameras do not enter control."""
    folder.mkdir(parents=True, exist_ok=True)
    if learned:
        from mqr.jepa.bimanual_memory import replay_policy
        audit = json.loads(checkpoint.read_text())
        turn = replay_policy(audit, "stack")
        if "blocks" in audit:
            check = next(b["rows"] for b in audit["blocks"]
                         if b["task"] == "stack" and b["phase"] == "return")
    else:
        def turn(yaw: float) -> float:
            return -yaw
    scene = Tower(assets)
    log = []
    try:
        for seed in ((8300, 8301) if learned else (7, 8)):
            row = scene.execute(seed, turn, record=True)
            if learned and "blocks" in audit:
                reference = next(item for item in check if item["index"] == seed)
                angles = np.array(row["angles"]) + np.deg2rad(audit["bias_deg"]["stack"])
                actual = np.column_stack((angles, row["turns"], row["signed_final_yaws"]))
                if row["success"] != reference["ok"] or not np.allclose(
                        actual, reference["observations"], atol=1e-13, rtol=0):
                    raise ValueError("Learning replay differs from the scored trial")
            track = np.stack(scene.poses)
            row["pose_sha256"] = hashlib.sha256(track.tobytes()).hexdigest()
            log.append(row)
            np.save(folder / f"poses_{seed}.npy", track)
    finally:
        scene.close()
    expected = REPORT.with_name("learned_takes.json" if learned else "geometry_takes.json")
    if log != json.loads(expected.read_text()):
        raise ValueError("Scored tower metrics or full physical traces differ")
    (folder / "stack_takes.json").write_text(json.dumps(log, indent=2, allow_nan=False) + "\n")


def display_view(m: mj.MjModel, d: mj.MjData, frame: int, detail: bool) -> mj.MjvCamera:
    """Three continuous transfers at 20 Hz. Camera cuts only, with no time edits."""
    from analysis.mqr_jepa_letter_replay import view

    local = (frame * 4 - 80) / 830
    i = int(np.clip(np.floor(local), 0, 2))
    phase = local - i
    x, y, z = d.body(NAMES[i]).xpos
    # Goal view includes all three levels after release.
    if frame >= 605:
        u = (frame - 605) / 63
        return view(m, 65 + 11 * u, -18 - 10 * u, .32, 0, -.074, .067, 39)
    if detail and phase >= .44:
        return view(m, 106 + 9 * phase, -16, .215, -.025, -.045, .098, 55)
    if phase < .18 or phase >= .8:
        return view(m, 90, -78, 1.05, 0, -.027, .058, 32)
    if (i != 1 and phase < .46) or (i == 1 and phase >= .45):
        az = 113 if i != 1 else 66
        return view(m, az + 5 * phase, -29, .231, x, y, .018 + z, 46)
    return view(m, 111 if i != 1 else 67, -48, .423, x * .62, y * .66 - .025,
                .061 + .43 * z, 40)


def render(poses: np.ndarray, output: Path, extra: np.ndarray | None = None,
           assets: Path = ASSETS) -> None:
    """Encode 668 25 Hz frames, with 232 optional close-up frames of another run."""
    from analysis.mqr_jepa_letter_replay import profile

    m = build_model(assets)
    d = mj.MjData(m)  # render only
    profile(m, 1280, 720)
    m.geom("backdrop").rgba[:3] = [.32, .39, .46]
    tracks = [(np.asarray(poses), 0)]
    if extra is not None:
        tracks.append((np.asarray(extra), 436))
    for track, _ in tracks:
        if track.shape != (2671, m.nq) or not np.isfinite(track).all():
            raise ValueError("Need a full 534-step tower recording at 100 Hz")
    output.parent.mkdir(exist_ok=True, parents=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "25", "-i", "-",
           "-an", "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p",
           "-threads", "6", "-movflags", "+faststart", str(output)]
    with mj.Renderer(m, height=720, width=1280) as r, subprocess.Popen(
            cmd, stdin=subprocess.PIPE) as process:
        for track, start in tracks:
            for frame in range(start, 668):
                d.qpos[:] = track[4 * frame]
                mj.mj_fwdPosition(m, d)
                r.update_scene(d, camera=display_view(m, d, frame, bool(start)))
                process.stdin.write(r.render().tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError("Video encoder failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("evaluate", "verify", "record", "render"))
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--learned", action="store_true",
                        help="Use the growth-arm return trials in record/render")
    parser.add_argument("--checkpoint", type=Path, help="Compact growth policy (implies --learned)")
    args = parser.parse_args()
    if args.checkpoint:
        args.learned = True
    if args.action in ("evaluate", "verify"):
        if args.learned:
            parser.error("--learned applies to record and render only")
        result = score(args.assets)
        if args.action == "verify":
            if result != json.loads(args.report.read_text()):
                raise ValueError("Repeat differs from the recorded panel")
            print("All paired episodes reproduced")
        else:
            args.report.parent.mkdir(exist_ok=True, parents=True)
            args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return
    if not args.cache:
        parser.error("--cache is required for recording and rendering")
    if args.action == "record":
        collect(args.cache, args.assets, args.learned, args.checkpoint or CHECKPOINT)
    else:
        if args.video is None:
            parser.error("--video is required for rendering")
        tracks = []
        rows = json.loads((args.cache / "stack_takes.json").read_text())
        if [r["seed"] for r in rows] != ([8300, 8301] if args.learned else [7, 8]):
            raise ValueError("Unexpected video panel")
        for row in rows:
            track = np.load(args.cache / f"poses_{row['seed']}.npy")
            if hashlib.sha256(track.tobytes()).hexdigest() != row["pose_sha256"]:
                raise ValueError("Recorded poses do not match the video manifest")
            tracks.append(track)
        render(tracks[0], args.video, tracks[1], args.assets)


if __name__ == "__main__":
    main()
