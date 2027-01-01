"""Paired controls for a two-arm dowel transfer and unedited 25 Hz display replay."""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
from pathlib import Path
import subprocess
import sys

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.mqr_jepa_letter_assets import verify
from mqr.jepa.bimanual_rod import ASSETS, make_model, run

REPORT = ROOT / "analysis/skill_checkpoints/rod08/paired.json"
FILM_SEEDS = (73, 88, 3, 2)
LEARNED = ROOT / "analysis/skill_checkpoints/bimanual08/deployment.json"


def panel(assets: Path = ASSETS) -> dict:
    """Use the same 24 paired starts under all four controllers."""
    trials = {}
    for name, rule, arms in (("geometry", None, "LR"), ("no_turn", lambda yaw: 0., "LR"),
                             ("left", None, "L"), ("right", None, "R")):
        rows = [run(seed, rule, assets=assets, active=arms) for seed in range(200, 224)]
        summary = {key: sum(row[key] for row in rows) for key in ("placed", "success", "unsafe")}
        summary["n"] = len(rows)
        for key in ("position_error_mm", "yaw_error_deg", "lift_mm", "dual_lift_mm"):
            summary[key] = float(np.mean([r[key] for r in rows]))
        keys = ("seed", "success", "placed", "unsafe", "lift_mm", "dual_lift_mm",
                "pads_frames", "interarm_frames", "peak_qvel", "position_error_mm",
                "yaw_error_deg", "worst10_mm", "worst10_deg", "released", "control_sha256")
        trials[name] = dict(summary=summary, rows=[{k: r[k] for k in keys} for r in rows])
        print(name, summary, flush=True)
    return dict(mujoco=mj.__version__, trials=trials)


def film(path: Path, turn: Callable[[float], float] | None = None,
         seeds: Sequence[int] = FILM_SEEDS, assets: Path = ASSETS,
         learned: Path | None = None) -> list[dict]:
    """Encode real solver samples only. The presentation camera never controls the arms."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = None
    if learned is not None:
        from mqr.jepa.bimanual_memory import replay_policy
        report = json.loads(learned.read_text())
        turn = replay_policy(report, "rod")
        seeds = range(8300, 8304)
        if "blocks" in report:
            previous = next(b["rows"] for b in report["blocks"]
                            if b["task"] == "rod" and b["phase"] == "return")
    episodes, rows = [], []
    for seed in seeds:
        trace = []
        row = run(seed, turn, assets=assets, trace=trace)
        if previous is not None:
            old = next(r for r in previous if r["index"] == seed)
            actual = [row["initial_yaw"] + np.deg2rad(report["bias_deg"]["rod"]),
                      row["turn"], row["signed_final_yaws"][0]]
            if old["ok"] != row["success"] or not np.allclose(
                    old["observations"][0], actual, atol=1e-10, rtol=0):
                raise ValueError("Mismatch with the learned return run. Check RGB-D backend.")
        rows.append(row)
        if len(trace) != 250:
            raise ValueError("Expected one 10 s episode at 25 Hz")
        episodes.append(trace)
    render(path, episodes, rows, assets)
    return rows


def render(path: Path, episodes: list, rows: list[dict], assets: Path = ASSETS) -> None:
    """Render the precomputed trajectories independently of perception and control."""
    from analysis.mqr_jepa_letter_replay import profile, view
    m = make_model(assets)
    d = mj.MjData(m)
    profile(m, 1280, 720)
    # A separate render-only scene. Put the non-colliding backdrop behind
    # the arms when viewed from the opposite side of the table.
    m.geom("backdrop").pos[1] = -.7
    m.geom("backdrop").rgba[:3] = [.58, .65, .72]
    m.light_diffuse[0, :] = [.28, .29, .30]
    shots = [
        ((87, -78, 1.17), (95, -76, 1.04)),
        ((251, -27, .94), (280, -45, .79)),
        ((290, -33, .72), (258, -23, .83)),
        ((250, -37, 1.23), (270, -82, .77)),
    ]
    args = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "25", "-i", "-",
            "-an", "-vcodec", "libx264", "-crf", "15", "-preset", "fast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    with mj.Renderer(m, height=720, width=1280) as renderer, subprocess.Popen(
            args, stdin=subprocess.PIPE) as writer:
        for i, poses in enumerate(episodes):
            start, end = np.array(shots[i % len(shots)])
            for k, state in enumerate(poses):
                d.qpos[:] = state
                mj.mj_fwdPosition(m, d)
                u = .5 - .5 * np.cos(np.pi * k / (len(poses)-1))
                az, el, distance = (1-u) * start + u * end
                x, y, z = d.body("dowel").xpos
                if i % len(shots) == 0:
                    x, y, z = 0, -.019, .044
                camera = view(m, az, el, distance, x, y, z+.035, 28)
                renderer.update_scene(d, camera=camera)
                writer.stdin.write(renderer.render().tobytes())
            print("Rendered", rows[i]["seed"], rows[i]["success"], flush=True)
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("FFmpeg failed")
    path.with_suffix(".json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=ASSETS)
    p.add_argument("--output", type=Path, default=REPORT)
    p.add_argument("--learned", action="store_true", help="Use the stored 8300–8303 return policy")
    p.add_argument("--checkpoint", type=Path, help="Deployment weights or full grow_shift.json")
    option = p.add_mutually_exclusive_group()
    option.add_argument("--film", type=Path)
    option.add_argument("--verify", action="store_true")
    args = p.parse_args()
    assets = verify(args.assets)
    if (args.learned or args.checkpoint) and not args.film:
        p.error("--learned and --checkpoint require --film")
    if args.film:
        checkpoint = args.checkpoint or (LEARNED if args.learned else None)
        film(args.film, assets=assets, learned=checkpoint)
        return
    result = panel(assets)
    if args.verify:
        if result != json.loads(args.output.read_text()):
            raise ValueError("Physical rerun disagrees with saved rows")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
