"""NVIDIA Reacher follow-up. Share only the static render context across serial SWM worlds.

The scene is generated separately from each environment's own real MjData.
Never transfer a state, goal, solver value, or action to a different environment.
The original E1 and CLEAR entry points and data directories remain separate.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import sys
from threading import get_ident
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_reacher_backend as backend
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_reacher_control as camera
from experiments import mqr_jepa_intact_eval as e1

DEV = camera.calibration.study.DEV/"reacher-native"
MODES = ("direct", "identity", "raw_ring", "local", "local_ring", "local_swap", "local_sum")


@contextmanager
def renderer():
    """Reuse one GL texture store and offscreen framebuffer for an identical model."""
    backend.nvidia_card()
    from dm_control.suite.reacher import Physics
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper

    expected = read(backend.output("nvidia"))
    owner = ReacherDMControlWrapper(task="qpos_match", seed=0)
    try:
        owner.reset(seed=0)
        owner.render()
        gl = backend.graphics(owner, "nvidia")
        fingerprint = backend.fingerprint(owner)
        check(gl == expected["gl"] and fingerprint == expected["facts"]["model"], "Changed reference renderer")
        shared = owner.env.physics.contexts
        thread = get_ident()
        checked = {}
        original = ReacherDMControlWrapper.render
        receipt = dict(gl=gl, model=fingerprint, calls=0, instances=0)

        def context(physics):
            check(get_ident() == thread and (physics is owner.env.physics or physics in checked),
                  "Access from a parallel thread or unidentified model")
            return shared

        def render(env, width=224, height=224, camera_id=None):
            check(get_ident() == thread and (width, height) == (224, 224)
                  and camera_id in (None, 0), "Nonstandard camera or parallel render")
            physics = env.env.physics
            if physics not in checked:
                check(env._task_name == "qpos_match" and type(physics) is Physics
                      and backend.fingerprint(env) == fingerprint, "Changed Reacher model")
                checked[physics] = 0
                receipt["instances"] += 1
            checked[physics] += 1
            receipt["calls"] += 1
            return original(env, width, height, camera_id)

        with patch.object(Physics, "contexts", property(context)), \
                patch.object(ReacherDMControlWrapper, "render", render):
            yield receipt
        check(receipt["calls"] == sum(checked.values()) and len(checked) > 0, "No real DMC camera calls")
    finally:
        owner.close()


def versions() -> dict:
    paths = [Path(__file__), Path(backend.__file__), backend.PROTOCOL, backend.output("nvidia"),
             Path(camera.__file__), Path(e1.__file__)]
    return {p.name: e1.sha256_file(p) for p in paths}


@contextmanager
def recorded():
    """Bind a per-batch GL receipt to the actual cell, including resumed development runs."""
    call, writer = e1.run_cell, e1.write_json
    sources = versions()

    def dispatch(evaluator, args, task, train, draw, mode, *rest):
        check(task == "reacher" and args.split == "dev" and mode in MODES, "Unexpected local trial")
        filename = f"dev-reacher-s{train}-e{draw}-{mode}.json"
        path = args.out/filename
        if path.exists():
            row = read(path)
            check(row["native"]["sources"] == sources, "Resume source drift")
            return call(evaluator, args, task, train, draw, mode, *rest)
        with renderer() as receipt:
            def save(target, data):
                check(target == path.resolve() and sources == versions(), "Unexpected write or code drift")
                data["native"] = dict(receipt, sources=sources)
                writer(target, data)

            with patch.object(e1, "write_json", save):
                return call(evaluator, args, task, train, draw, mode, *rest)

    with patch.object(e1, "run_cell", dispatch):
        yield


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", type=Path)
    args = p.parse_args()
    smoke = args.smoke is not None
    directory = args.smoke or DEV
    if smoke:
        check(e1.DEFAULT_HOME/"cache" in directory.resolve().parents and not directory.exists(),
              "Use a new cache directory")
    else:
        camera.split(e1.DEFAULT_HOME, e1.DEFAULT_HOME/"cache/dev-v2-reacher-400.json")
    weights = [3072] if smoke else e1.TRAINING_SEEDS
    argv = [__file__, "--tasks", "reacher", "--train-seeds", *map(str, weights), "--eval-seeds",
            str(32171 if smoke else camera.DRAW), "--n-dev", "12" if smoke else "100",
            "--modes", *MODES, "--out", str(directory)]
    with patch.object(camera, "ARMS", MODES), camera.registered(smoke), recorded(), patch.object(sys, "argv", argv):
        e1.main()


if __name__ == "__main__":
    main()
