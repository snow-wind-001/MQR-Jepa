"""Causal, macro-keyed dual-arm orientation transfer and held-out reuse checks."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np

from experiments.mqr_jepa_letter_assets import DEFAULT
from mqr.jepa.bimanual_memory import TurnBank, Example, unit
from mqr.jepa.letter_control import Arranger, Detector
from mqr.jepa.letter_scene import LetterScene

OUT = Path("analysis/skill_checkpoints/bimanual08")
TASKS = ("letters", "stack", "rod", "cube")
BIAS = dict(zip(TASKS, (0., 9., -9., 12.)))
MODES = ("grow", "frozen", "single", "cache", "fixed", "geometry")


@lru_cache(maxsize=1)
def letters() -> tuple[LetterScene, Detector]:
    return LetterScene(DEFAULT), Detector(DEFAULT / "sim/jepa.xml")


def execute(task: str, i: int, turn) -> dict:
    if task == "letters":
        scene, detector = letters()
        q = scene.reset("pilot", i)
        ctrl = Arranger(detector, lambda x: turn(float(x[1, 0])), scene.observe, scene.advance, q)
        moves = ctrl.run()
        while scene.steps < scene.horizon:
            scene.advance(ctrl.q.ravel())
        r = scene.result()
        mat = scene.data.xmat[scene.ids]
        end = np.arctan2(mat[:, 3], mat[:, 0])
        return dict(success=r["sorted_and_lifted"],
                    signed_final_yaws=[float(end["JEPA".index(m["letter"])]) for m in moves],
                    applied=[m["applied"] for m in moves])
    if task == "stack":
        from mqr.jepa.bimanual_stack import run
        r = run(i, turn)
        return dict(r, applied=r["turns"])
    if task == "rod":
        from mqr.jepa.bimanual_rod import run
        r = run(i, turn)
        return dict(r, applied=[r["turn"]])
    if task != "cube":
        raise ValueError(task)
    from mqr.jepa.bimanual_cube import run
    rng = np.random.default_rng([9871, i])
    angles = rng.choice([-180, -90, 90, 180], 2) + rng.uniform(-4, 4, 2)
    pair = (angles+180.) % 360. - 180.
    return run(tuple(pair.tolist()), turn)


def episode(task: str, i: int, bank: TurnBank | None, bias: float = 0.) -> dict:
    """Run before feedback. Offset only the decision channel, not the grasping IK."""
    before = []

    def turn(yaw: float) -> float:
        y = yaw + math.radians(bias)
        a = -y if bank is None else bank.turn(task, y)
        before.append((y, a))
        return a

    r = execute(task, i, turn)
    applied = r.get("applied", [a for _, a in before])
    final = r["signed_final_yaws"]
    data = [[y, a, f] for (y, _), a, f in zip(before, applied, final, strict=True)]
    pred = [float(np.sum((bank.predict(task, y, a)-unit(f))**2)) for y, a, f in data] if bank else []
    return dict(index=i, ok=bool(r["success"]), observations=data, prediction_sse=pred)


def collect(rows: list[dict]) -> list[Example]:
    return [tuple(x) for row in rows for x in row["observations"]]


def experiment(mode: str, stress: bool, source: list[Example]) -> dict:
    bank = TurnBank(mode, source)
    rows = []
    pre = {}
    for phase, tasks, start, n in [("support", TASKS, 8100, 5), ("new", TASKS, 8200, 6),
                                   ("return", TASKS[::-1], 8300, 6)]:
        for task in tasks:
            bias = BIAS[task] if stress else 0.
            if phase == "support":
                first = [episode(task, i, bank, bias) for i in range(start, start+n)]
                val = bank.admit(task, collect(first[:3]), collect(first[3:]))
                pre[task] = dict(rows=first, validation=val)
                # First independent block before observing any subsequent task.
                block = [episode(task, i, bank, bias) for i in range(8200, 8206)]
                rows.append(dict(phase="immediate", task=task, rows=block))
            else:
                block = [episode(task, i, bank, bias) for i in range(start, start+n)]
                rows.append(dict(phase=phase, task=task, rows=block))
            print(mode, stress, phase, task, sum(r["ok"] for r in block), flush=True)
    return dict(mode=mode, stress=stress, bias_deg=BIAS if stress else dict.fromkeys(TASKS, 0.),
                support=pre, blocks=rows, slots={k: v.weights.tolist() for k,v in bank.slots.items()},
                base=bank.base.weights.tolist())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("source", *MODES))
    p.add_argument("--stress", action="store_true")
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / ("source.json" if args.mode == "source" else
                          f"{args.mode}_{'shift' if args.stress else 'clean'}.json")
    if args.mode == "source":
        result = [episode("letters", i, None) for i in range(8000, 8008)]
    else:
        source = collect(json.loads((args.output/"source.json").read_text()))
        result = experiment(args.mode, args.stress, source)
    if letters.cache_info().currsize:
        letters()[0].close()
    if args.verify:
        if json.loads(path.read_text()) != result:
            raise ValueError(f"Differing record {path}")
        print("Verified", path)
    else:
        with path.open("x") as f:
            json.dump(result, f, allow_nan=False, indent=1)


if __name__ == "__main__":
    main()
