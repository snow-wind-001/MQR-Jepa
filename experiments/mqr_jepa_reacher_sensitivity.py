"""Replay the locked Reacher subset using a separately registered GL backend."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, check_cell, read
from analysis import mqr_jepa_reacher_native as validation
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_intact_panel as panel
from experiments import mqr_jepa_intact_progress as progress
from experiments import mqr_jepa_reacher_native as native

PARENT = "3e5eece092ae13025c5aa045e6700220e751f450ecf5667db1463a99cb51b182"
MESA = native.DEV.parent.parent/"e1_official"
DEST = MESA.parent/"e1_sensitivity_reacher_nvidia"
HOME = e1.DEFAULT_HOME
PROTOCOL = ROOT/"analysis/mqr_jepa_reacher_sensitivity_protocol.md"


def layout(smoke: bool) -> dict:
    """Read only the parent specification. Never use official outcomes for locking."""
    original = panel.validate_lock(panel.selection(MESA, PARENT))
    plan = dict(original, tasks=["reacher"], expected_cells=9, missing_reset_seed={},
                primary="Direct by backend and paired progress_ring minus Direct on NVIDIA Reacher",
                workers={"reacher": 1})
    if smoke:
        plan.update(split="dev", train_seeds=[3072], eval_seeds=[32171], n_eval=12, expected_cells=1)
    return plan


def names(design: dict) -> dict[str, tuple]:
    return {k.replace("official-", design["split"]+"-", 1): v
            for k, v in panel.filenames(design).items()}


def additional() -> dict:
    paths = (Path(__file__), PROTOCOL, Path(validation.__file__),
             ROOT/"analysis/mqr_jepa_reacher_sensitivity.py")
    return {str(p.relative_to(ROOT)): e1.sha256_file(p) for p in paths}


def freeze(folder: Path, smoke: bool) -> str:
    """Register all sources and the rendering device before any rollout begins."""
    check(not folder.exists(), "Preserve existing registrations")
    panel.create(folder/"design.json", dict(parent=PARENT, design=layout(smoke), code=panel.sources(),
                 runtime=panel.environment(), native=native.versions(), device=native.backend.nvidia_card(),
                 extension=additional(), created_ns=time.time_ns()))
    return e1.sha256_file(folder/"design.json")


def locked(folder: Path, key: str, smoke: bool) -> dict:
    lock = panel.selection(folder, key)
    check(lock["parent"] == PARENT and lock["design"] == layout(smoke)
          and lock["runtime"] == panel.environment() and lock["code"] == panel.sources()
          and lock["device"] == native.backend.nvidia_card() and lock["native"] == native.versions()
          and lock["extension"] == additional(), "Changed sensitivity protocol")
    return lock


def validate(folder: Path, key: str, lock: dict, name: str) -> dict:
    """Verify the ticket, upstream file, computations, physical device and GL receipt."""
    panel.bind_cell(folder, name, key)
    row = read(folder/name)
    validation.check_receipt(row)
    check(row["sensitivity"] == key and read(folder/"requests"/name)["requested_ns"] > lock["created_ns"],
          "Missing prior request")
    match = names(lock["design"])[name]
    if lock["design"]["split"] == "official":
        panel.validate_row(lock, row, match)
    else:
        check_cell(row)
        check(row["n_eval"] == 12 and row["split"] == "dev" and row["adapter"] == lock["design"]["adapters"][match[-1]]
              and match == tuple(row[k] for k in ("task", "train_seed", "eval_seed", "mode")),
              "Unexpected wiring input")
    src = HOME/"cache/upstream"/folder.name/name.replace(".json", ".txt.json")
    check(e1.sha256_file(src) == row["upstream_sha256"], "Changed upstream evidence")
    actual = read(src)
    check(row["episode_successes"] == actual["metrics"]["episode_successes"]
          and row["starts"] == [list(x) for x in zip(actual["eval_episodes"], actual["eval_start_steps"], strict=True)],
          "Different upstream results")
    if row["mode"] != "direct":
        panel.validate_pair(read(folder/(name.rsplit("-", 1)[0]+"-direct.json")), row)
    return row


@contextmanager
def recorded(folder: Path, lock: dict, key: str):
    original, writer = e1.run_cell, e1.write_json
    expected = names(lock["design"])

    def collect(evaluator, args, task, train, draw, mode, *rest):
        name = f"{args.split}-{task}-s{train}-e{draw}-{mode}.json"
        check(expected[name] == (task, train, draw, mode) and folder == args.out, "Unplanned request")
        if (folder/name).exists():
            return validate(folder, key, lock, name)
        panel.bind_cell(folder, name, key, before=True)
        print("NATIVE", train, draw, mode, flush=True)
        upstream = HOME/"cache/upstream"/folder.name/name.replace(".json", ".txt.json")
        check(not upstream.exists(), "Unclaimed upstream output")
        with native.renderer() as receipt:
            def save(path, data):
                check(path == folder/name and lock["extension"] == additional()
                      and native.versions() == lock["native"], "Recording drift")
                data["native"] = dict(receipt, sources=lock["native"])
                data.update(sensitivity=key, upstream_sha256=e1.sha256_file(upstream))
                validation.check_receipt(data)
                writer(path, data)

            transcript = HOME/"cache"/"upstream"/folder.name/(name+".log")
            transcript.parent.mkdir(parents=True, exist_ok=True)
            with patch.object(e1, "write_json", save), transcript.open("a", encoding="utf-8") as output, \
                    redirect_stdout(output):
                original(evaluator, args, task, train, draw, mode, *rest)
        return validate(folder, key, lock, name)

    with patch.object(e1, "run_cell", collect):
        yield


def run(folder: Path, key: str, smoke: bool) -> None:
    lock = locked(folder, key, smoke)
    d = lock["design"]
    panel.verify_assets(HOME, ["reacher"])
    argv = [__file__, "--out", str(folder), "--split", d["split"], "--tasks", "reacher",
            "--train-seeds", *map(str, d["train_seeds"]), "--eval-seeds", *map(str, d["eval_seeds"]),
            "--modes", *d["modes"], "--gain", str(d["gain"]), "--harmonic", str(d["harmonic"]),
            "--n-dev", str(d["n_eval"])]
    with progress.registered(), recorded(folder, lock, key), patch.object(sys, "argv", argv):
        e1.main()
    check(locked(folder, key, smoke) == lock, "Design drift at close")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("smoke", "freeze", "run"))
    p.add_argument("--pilot", type=Path)
    p.add_argument("--selection")
    args = p.parse_args()
    smoke = args.command == "smoke"
    directory = args.pilot.resolve() if args.pilot else DEST
    check((smoke and HOME/"cache" in directory.parents) or (not smoke and args.pilot is None),
          "Isolate interface samples")
    if args.command != "run":
        key = freeze(directory, smoke)
        print("Design", key, flush=True)
        if not smoke:
            return
    else:
        key = args.selection or ""
    run(directory, key, smoke)


if __name__ == "__main__":
    main()
