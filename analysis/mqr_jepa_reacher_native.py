"""Verify NVIDIA Reacher rollouts and compare paired interventions with the Mesa panel."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_reacher_control as camera
from analysis.mqr_jepa_intact_audit import check, executed, read
from analysis.mqr_jepa_intact_outcomes import Outcomes, analyze, load_rows
from experiments import mqr_jepa_reacher_native as native


def same_prefix(base: dict, current: dict) -> dict:
    """Compare only shared data. Different t=25 views are the treatment in this test."""
    for k in ("starts", "train_seed", "eval_seed", "task", "n_eval", "checkpoint", "evaluation_config",
              "physical_gpu_uuid", "sdpa", "manifest_sha256", "action_history", "runtime_source_sha256"):
        check(base[k] == current[k], "Different Reacher trial "+k)
    left, right = base["trace"], current["trace"]
    for k in ("module_inputs", "initial_history_sha256", "action_statistics_sha256", "first_plan_executed_sha256"):
        check(left[k] == right[k], "Bad common plan "+k)
    check(left["solver_calls"][0] == right["solver_calls"][0]
          and np.array_equal(np.minimum(left["live_steps"], 25), np.minimum(right["live_steps"], 25)),
          "Altered initial plan or prefix duration")
    slots = left["solver_calls"][1]["slots"]
    here, there = left["solver_calls"][1], right["solver_calls"][1]
    check(there["slots"] == slots and all(here["inputs"][k] == there["inputs"][k] for k in ("action", "goal")),
          "Unequal survivor, goal or executed action history")
    a, b = executed(base), executed(current)
    count = min(len(a), len(b))
    active = np.arange(count)[:, None] < np.minimum(left["live_steps"], right["live_steps"])
    changes = (a[:count] != b[:count]).any(2) & active
    terminal = np.not_equal(left["live_steps"], right["live_steps"])
    outcomes = np.not_equal(base["episode_successes"], current["episode_successes"])
    check(not changes[:25].any() and not np.any((terminal | outcomes) & ~changes.any(0)),
          "Reacher outcome or stop changed without a new post-intervention command")
    old, new = [camera.decode(log["camera"][1]["observed"]) for log in (left, right)]
    check(old.shape == new.shape == (len(slots), 224, 224, 3), "Unequal image shapes")
    return dict(live=len(slots), live_slots=slots, pixel_gap=native.backend.study.render.view_gap(old, new),
                changed=int(changes.any(0).sum()), common_commands=int(active.sum()))


def check_receipt(row: dict) -> None:
    """Require one physical camera per environment, one render per reset and real step."""
    expected = read(native.backend.output("nvidia"))
    info = row["native"]
    check(row["render_environment"]["MUJOCO_EGL_DEVICE_ID"] == str(info["gl"]["egl"])
          and info["gl"] == expected["gl"] and info["model"] == expected["facts"]["model"]
          and info["sources"] == native.versions() and info["instances"] == row["n_eval"]
          and info["calls"] == row["n_eval"]+sum(row["trace"]["live_steps"]), "Unexpected renderer receipt")


def contrast(folder: Path, mesa: Path) -> dict:
    """Report each method against controls without selecting the best on this sample."""
    methods = [m for m in native.MODES if m != "identity"]
    a = load_rows(folder, methods)
    b = load_rows(mesa, methods)
    check(all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("task", "train", "start", "live")),
          "Unmatched camera cohort")
    values = {**a.success, **{"mesa_"+m: v for m, v in b.success.items()}}
    result = {}
    for candidate, controls in (("native_direct", []), ("local", ["mesa_local"]),
                                ("local_ring", ["local", "local_swap", "local_sum"]), ("raw_ring", [])):
        if candidate == "native_direct":
            # This is the only contrast with the Mesa Direct as its baseline.
            table = {"direct": b.success["direct"], candidate: a.success["direct"]}
        else:
            table = {k: values[k] for k in ["direct", candidate, *controls]}
        result[candidate] = analyze(Outcomes(a.task, a.train, a.start, a.live, table), candidate, controls)
    return dict(contrasts=result)


def audit(folder: Path, smoke: bool) -> dict:
    other = native.e1.DEFAULT_HOME/"cache/view-run-1" if smoke else native.camera.OUTPUT
    check((other/"camera_control.json").is_file(), "Need the audited Mesa panel")
    reference = read(other/"camera_control.json")
    with patch.object(native.camera, "ARMS", native.MODES), \
            patch.object(camera, "contrast", lambda root: contrast(root, other)):
        # This also replays each command with an independent, non-shared GL context.
        data = camera.audit(folder, smoke)
    comparisons = {}
    for s in data["inputs"]["train_seeds"]:
        key = f"dev-reacher-s{s}-e{32171 if smoke else camera.DRAW}-"
        for name in native.MODES:
            check_receipt(read(folder/(key+name+".json")))
        filename = key+"direct.json"
        check(reference["inputs"]["file_sha256"][filename] == native.e1.sha256_file(other/filename),
              "Cross-renderer reference changed")
        comparisons[str(s)] = same_prefix(read(other/filename), read(folder/filename))
    return dict(data, scope="wiring_only" if smoke else "paired_reacher_renderer_development",
                common=comparisons, reference=native.e1.sha256_file(other/"camera_control.json"),
                native_audit=native.e1.sha256_file(Path(__file__)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    folder = args.smoke or native.DEV
    native.backend.nvidia_card()
    data = audit(folder, bool(args.smoke))
    target = folder/"native_control.json"
    if target.exists() or args.verify:
        check(read(target) == data, "Renderer comparison changed")
    else:
        native.e1.write_json(target, data)
    for name, results in data.get("contrasts", {}).items():
        for comparator, record in results["comparisons"].items():
            print(name, comparator, record["overall"], record["training_sign_flip_p_two"])


if __name__ == "__main__":
    main()
