"""Collect, evaluate or verify the dual-PiPER RGB-D letter task (no network I/O)."""
from __future__ import annotations

import argparse
import atexit
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.mqr_jepa_letter_assets import DEFAULT, verify
from mqr.jepa.letter_control import Arranger, Detector, geometric
from mqr.jepa.letter_scene import LETTERS, PUBLIC, SPLITS, LetterScene

OUTPUT = ROOT / "analysis/results/mqr_jepa_v4/letters"
MODES = ("explore", "geometry", "ring", "clear", "no_ring", "cache")
WORK = {}


def digest(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


def setup(cfg: argparse.Namespace) -> None:
    scene = LetterScene(cfg.assets)
    atexit.register(scene.close)
    WORK.clear()
    WORK.update(scene=scene, detector=Detector(cfg.assets / "sim/jepa.xml"), cfg=cfg)
    if cfg.mode not in ("geometry", "explore"):
        from mqr.jepa.letter_predictor import load_planner
        WORK["turn"] = load_planner(cfg.output, cfg.mode)


def episode(index: int) -> dict:
    cfg, scene = WORK["cfg"], WORK["scene"]
    q = scene.reset(cfg.split, index)
    if cfg.mode == "explore":
        # Commands sampled independently of glyph yaw, without demonstrations.
        rng = np.random.default_rng([9001, SPLITS[cfg.split], index])
        def turn(history: np.ndarray) -> float:
            return float(rng.uniform(-1.34, 1.34))
    else:
        turn = WORK.get("turn", geometric)

    requested, applied = [], []

    def step(a: np.ndarray) -> None:
        requested.append(a.copy())
        scene.advance(a)
        applied.append(scene.data.ctrl.copy())

    control = Arranger(WORK["detector"], turn, scene.observe, step, q)
    moves = control.run(cfg.passes)
    finish = scene.steps
    while scene.steps < scene.horizon:
        step(control.q.ravel())
    r = scene.result()
    for move in moves:
        j = int(move["arm"] == "R") * 8 + 5
        move["q6_at_release"] = float(applied[move["release"] - 1][j])
    if cfg.split == "film":
        path = cfg.output / "replay"
        path.mkdir(parents=True, exist_ok=True)
        suffix = "_retry" if cfg.passes == 2 else ""
        file = path / f"{cfg.mode}{suffix}_{index:02d}.npz"
        evidence = dict(requested=requested, applied=applied, final=scene.data.qpos)
        if cfg.verify or file.exists():
            with np.load(file) as saved:
                if not all(np.array_equal(saved[k], v) for k, v in evidence.items()):
                    raise ValueError(f"Controls or final state differ from {file}")
        else:
            np.savez_compressed(file, **evidence)
    return dict(index=index, active=finish, moves=moves, requested_sha256=digest(requested),
                applied_sha256=digest(applied), **r)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    both = sum(len({m["arm"] for m in r["moves"]}) == 2 for r in rows)
    lifts = np.array([r["lifted"] for r in rows])
    pitch = np.array([r["final"]["gaps_mm"] for r in rows])
    turns = [m for r in rows for m in r["moves"]]
    return dict(episodes=n, success=sum(r["success"] for r in rows),
                precise=sum(r["precise"] for r in rows),
                sorted_and_lifted=sum(r["sorted_and_lifted"] for r in rows),
                bilateral_lifts=int(lifts.sum()), used_both_arms=both,
                wrist_fits=sum(m["wrist"] is not None for m in turns), transfers=len(turns),
                observed_outcomes=sum(m["outcome"] is not None for m in turns),
                unsafe=sum(r["unsafe"] for r in rows), interarm_frames=sum(r["interarm_frames"] for r in rows),
                mean_abs_pitch_mm=float(abs(pitch - 89.).mean()),
                mean_abs_yaw_deg=float(np.mean([r["final"]["yaw_deg"] for r in rows])),
                mean_active_s=float(np.mean([r["active"] for r in rows]) / 20))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=DEFAULT)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--split", choices=(*SPLITS, *PUBLIC), required=True)
    p.add_argument("--count", type=int)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--passes", type=int, default=1, choices=(1, 2))
    p.add_argument("--verify", action="store_true", help="rerun and check against existing result")
    args = p.parse_args()
    verify(args.assets)
    if args.mode == "explore" and args.split not in ("pilot", "train", "dev"):
        p.error("Exploration is restricted to training and development")
    sizes = dict(train=192, dev=24, test=48, pilot=12, film=9)
    n = args.count or sizes.get(args.split, 80)
    if n <= 0 or args.workers <= 0:
        p.error("Need positive counts")
    args.output.mkdir(parents=True, exist_ok=True)
    tag = f"{args.split}_{args.mode}" + ("_retry" if args.passes == 2 else "")
    path = args.output / f"{tag}.json"
    if path.exists() and not args.verify:
        p.error(f"{path} already exists, use --verify or choose a different output directory")
    if args.verify and not path.exists():
        p.error(f"Nothing to verify at {path}")
    if args.workers == 1:
        setup(args)
        try:
            rows = [episode(i) for i in range(n)]
        finally:
            WORK["scene"].close()
    else:
        with get_context("spawn").Pool(args.workers, setup, (args,)) as pool:
            rows = []
            for r in pool.imap(episode, range(n)):
                rows.append(r)
                if len(rows) % 12 == 0:
                    print(tag, len(rows), "/", n, flush=True)
    report = dict(mujoco=mj.__version__, split=args.split, mode=args.mode, passes=args.passes,
                  summary=summarize(rows), rows=rows)
    print(json.dumps(report["summary"], indent=2))
    if args.verify:
        if json.loads(path.read_text()) != report:
            raise RuntimeError(f"Run differs from {path}")
        print("Verified", path)
    else:
        with path.open("x") as f:
            json.dump(report, f, allow_nan=False, indent=1)


if __name__ == "__main__":
    main()
