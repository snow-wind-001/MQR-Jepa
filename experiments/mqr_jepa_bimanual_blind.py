"""Unannounced switches. The hidden calibration is independent of the task."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments.mqr_jepa_bimanual_stream import TASKS, OUT, collect, execute, letters
from mqr.jepa.bimanual_memory import BlindAlignment

MODES = ("ring", "cache", "replace", "immediate", "frozen")


def schedule(seed: int) -> list[tuple[str, int, float]]:
    """Balance macros separately from changes of the scalar measuring offset."""
    rng = np.random.default_rng([8361, seed])
    stream = []
    for change in (0., 11., -10., 0., -10., 11., -10., 0.):
        tasks = list(rng.permutation(TASKS))
        tasks += list(rng.choice(TASKS, int(rng.integers(0, 3))))
        for task in tasks:
            stream.append((str(task), 9000+100*seed+len(stream), change))
    return stream


def run(mode: str, seed: int, source: list) -> list:
    controller = BlindAlignment(source, mode)
    results = []
    for task, i, bias in schedule(seed):
        history = []

        def turn(angle: float) -> float:
            # This adapter contains simulated sensor bias. The learner sees only y.
            y = angle + math.radians(bias)
            a = controller.turn(y)
            history.append((y, a))
            return a

        r = execute(task, i, turn)
        applied = r.get("applied", [a for _, a in history])
        end = r["signed_final_yaws"]
        examples = [(y, a, f) for (y, _), a, f in zip(history, applied, end, strict=True)]
        status = controller.feedback(examples)
        results.append(dict(task=task, index=i, shift=bias, ok=bool(r["success"]), **status))
    print(mode, seed, sum(item["ok"] for item in results), "/", len(results), flush=True)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=MODES)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    source = collect(json.loads((args.output/"source.json").read_text()))
    runs = [run(args.mode, seed, source) for seed in range(4)]
    if letters.cache_info().currsize:
        letters()[0].close()
    path = args.output / f"blind_{args.mode}.json"
    if args.verify:
        if json.loads(path.read_text()) != runs:
            raise ValueError("Blind replay differs")
    else:
        with path.open("x") as f:
            json.dump(runs, f, allow_nan=False, indent=1)
