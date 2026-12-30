"""Make the independent Cube replays deterministic. No simulator or scoring check is bypassed."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from hashlib import sha256
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_cube_reset as cube

FAILED = "b78942d306a5ce4456f58494aa0f442c51af378e1af83a3153bb21c403f12af7"
ORIGINAL = {
    "design.json": "965e0fca28d03b30ad5b1b3d560d763cd4e4242dc183217662728e3c980eafe9",
    "submitted.json": "5d701b33b1e8aeb1fee4a75f144292d121445efc4156ada82155ed5493e98c13",
    "submitted.verified.json": "f9d7939f6e4854921d0f53e777d85f43ec6557a0ecbee522d562682d8bea3e13",
    "cube_positions.json": "91bcbdd97fee5c581a62c86a005b408f4bb265a97804664586aec74bbc7ff64e",
    "outcomes.json": "58fb8b8ab9871d05facf4e916d38fb1b1494fcb31a0204e1028f87a405b0b660",
}
PUBLIC = ("temporal_world", "e5_study")
AUDIT = ("temporal_prefix", "temporal_replan", "response_precision", *PUBLIC)
PATHS = {f"analysis/mqr_jepa_{name}.py": name for name in (*AUDIT, "temporal_attribution", "revision_evidence")}
PATHS.update({f"experiments/mqr_jepa_{name}.py": name for name in
              ("temporal_replan", "temporal_response", "revision_evidence")})


def sha(file: Path) -> str:
    return sha256(file.read_bytes()).hexdigest()


def stage(first: Path, new: Path) -> None:
    """Copy only signed inputs. Original outcomes and incomplete attempts stay in the old directory."""
    log = ROOT / ".external/jepa-study/log/temporal_prefix-cube-double-1.log"
    check(sha(log) == FAILED and not (first/"outcomes.verified.json").exists(), "Changed failure record")
    new.mkdir(exist_ok=True, parents=True)
    for name, signature in ORIGINAL.items():
        path = first / name
        check(sha(path) == signature, "Changed original Cube attempt")
        if name == "outcomes.json":
            continue
        dest = new / name
        if not dest.exists():
            with dest.open("xb") as f:
                f.write(path.read_bytes())
        check(sha(dest) == signature, "Changed original Cube credentials")


def compare(previous: dict, paired: dict) -> dict:
    """Only the diagnostic norm of the independent minus original trajectory may change."""
    def split(row):
        outer = {k: v for k, v in row.items() if k != "cells"}
        fields = {}
        for cell, case in row["cells"].items():
            plain = {k: v for k, v in case.items() if k != "checks"}
            plain["checks"] = {}
            for method, data in case["checks"].items():
                value = data["physics"]
                check(type(value) is float and 0 <= value <= 1.e-8, "Cube outside original tolerance")
                fields[cell+"/"+method] = value
                plain["checks"][method] = {k: v for k, v in data.items() if k != "physics"}
            outer.setdefault("cells", {})[cell] = plain
        return outer, fields

    left, a = split(previous)
    right, b = split(paired)
    check(left == right and a.keys() == b.keys() and a, "Other independent Cube fields changed")
    return dict(original=a, paired=b, changed=sum(a[k] != b[k] for k in a))


@contextmanager
def paired_reset():
    from stable_worldmodel.envs.ogbench.cube_env import CubeEnv
    import mujoco

    original = CubeEnv.reset
    trace, tag = {}, sha256()

    def reset(env, seed=None, options=None):
        check(type(seed) is int and 11 <= seed <= 110 and options is None, "Unexpected audit reset")
        obs = cube._seeded_reset(env, original, 11, seed-11, seed, options)
        fields = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(env._model, fields), np.float64)
        mujoco.mj_getState(env._model, env._data, state, fields)
        check(np.isfinite(state).all(), "Invalid audit reset")
        tag.update(bytes([seed]))
        tag.update(state.astype("<f8", copy=False).tobytes())
        trace["resets"] = trace.get("resets", 0) + 1
        return obs

    with patch.object(CubeEnv, "reset", reset):
        yield trace
    check(trace.get("resets", 0) >= 100, "No independent Cube trajectories")
    trace["states"] = tag.hexdigest()


def main(argv: list[str]) -> None:
    check(len(argv) >= 3 and argv[0] in PATHS, "Unsupported Cube replay script")
    program, args = argv[0], argv[1:]
    kind = PATHS[program]
    flag = "--task" if kind in PUBLIC else "--panel" if kind == "revision_evidence" else "--scope"
    check(args.count(flag) == 1 and args[args.index(flag)+1] in (
        ("temporal_cube", "response_cube") if flag == "--panel" else ("cube",)), "Cube only")
    origin, fresh = None, None
    if kind not in PUBLIC:
        from experiments import mqr_jepa_temporal_prefix as prior
        origin, fresh = prior.PREFIX / "cube", prior.PREFIX / "paired/cube"
        stage(origin, fresh)
        prior.PREFIX = fresh.parent
        if kind != "temporal_prefix":
            check(read(fresh/"outcomes.verified.json") == dict(record=sha(fresh/"outcomes.json"))
                  and read(fresh/"comparison.json") == compare(read(origin/"outcomes.json"),
                                                               read(fresh/"outcomes.json")),
                  "Incomplete paired prefix")
    independent = program.startswith("analysis/") and kind in AUDIT
    if kind == "e5_study":
        from experiments import mqr_jepa_e5_runtime as e5
        e5.device()
        e5.start()
    files = [Path(__file__), Path(cube.__file__), ROOT / program, ROOT/"analysis/mqr_jepa_cube_replay_protocol.md",
             ROOT/"test_mqr_jepa_cube_replay.py"]
    proof = dict(rule=cube.RULE, draw=11, failure=FAILED,
                 code={str(f.relative_to(ROOT)): sha(f) for f in files})
    sys.argv = [program, *args]
    with paired_reset() if independent else nullcontext() as trace:
        runpy.run_path(str(ROOT/program), run_name="__main__")
    if independent and "--pilot" not in args:
        from experiments.mqr_jepa_pusht_arrivals import save
        verify = "--verify" in args
        location = ROOT/"analysis/results/mqr_jepa_v4/route_a/cube_audit"
        proof.update(trace=trace, command=[program, *[arg for arg in args if arg != "--verify"]])
        check(all(sha(ROOT/k) == v for k, v in proof["code"].items()), "Changed independent reset policy")
        save(location/(kind+".json"), proof, verify)
        if kind == "temporal_prefix" and verify:
            stage(origin, fresh)
            check(read(fresh/"outcomes.verified.json") == dict(record=sha(fresh/"outcomes.json")),
                  "No exact second audit")
            diff = compare(read(origin/"outcomes.json"), read(fresh/"outcomes.json"))
            save(fresh/"comparison.json", diff, False)
        print("Verified independent Cube reset sequence", kind, trace["resets"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
