"""Require both successful seeded replays before consuming a Cube report."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_cube_replay as reset
from analysis.mqr_jepa_intact_audit import check, read
from experiments.mqr_jepa_pusht_arrivals import save

sha = reset.sha
BASE = ROOT/"analysis/results/mqr_jepa_v4/route_a"
SUPPLEMENT = BASE/"cube_audit"
DEV = BASE/"e1_development/temporal-trust"
REPORT = {
    "temporal_prefix": DEV/"prefix/paired/cube/outcomes.json",
    "temporal_replan": DEV/"replan/cube/outcomes.json",
    "response_precision": DEV/"response/cube/outcomes.json",
    "temporal_world": BASE/"e1_temporal/mesa/audit-cube.json",
    "e5_study": BASE/"e5_causal/mesa/audit-cube.json",
}


def inspect(kind: str, proof: dict, log: str, selection: str | None) -> None:
    program = "analysis/mqr_jepa_"+kind+".py"
    command = [program, "--scope", "cube"]
    if kind in reset.PUBLIC:
        check(selection and len(selection) == 64, "Missing formal selection")
        command = [program, "--task", "cube", "--backend", "mesa", "--selection", selection]
    expected = [program, "analysis/mqr_jepa_cube_replay.py", "experiments/mqr_jepa_cube_reset.py",
                "analysis/mqr_jepa_cube_replay_protocol.md", "test_mqr_jepa_cube_replay.py"]
    check(proof["code"] == {k: sha(ROOT/k) for k in expected} and
          proof["failure"] == reset.FAILED and proof["rule"] == reset.cube.RULE and proof["draw"] == 11 and
          proof["command"] == command, "Unbound audit or pilot arguments")
    calls = proof["trace"]["resets"]
    check(calls >= (900 if kind in reset.PUBLIC else 100) and len(proof["trace"]["states"]) == 64 and
          (kind != "temporal_prefix" or calls == 900), "Truncated replay")
    marker = f"Verified independent Cube reset sequence {kind} {calls}"
    check(log.splitlines().count(marker) == 2 and "Traceback (" not in log, "Missing paired reset passes")


def confirm(kind: str, log: Path, verify: bool) -> None:
    source, extra = REPORT[kind], SUPPLEMENT/(kind+".json")
    marker = source.with_suffix(".verified.json")
    check(read(marker) == dict(record=sha(source)), "Missing independent replay")
    design = source.parent/"design.json"
    receipt = dict(result=sha(source), marker=sha(marker), reset=sha(extra), log=sha(log),
                   design=sha(design), inspector=sha(Path(__file__)))
    inspect(kind, read(extra), log.read_text(), receipt["design"] if kind in reset.PUBLIC else None)
    if kind in reset.PUBLIC:
        check(read(source)["selection"] == receipt["design"], "Changed public panel")
    else:
        check(read(source)["source"] == sha(source.parent/"submitted.json"), "Changed native input")
    if kind == "temporal_prefix":
        failed = DEV/"prefix/cube"
        reset.stage(failed, source.parent)
        comparison = source.parent/"comparison.json"
        check(reset.compare(read(failed/"outcomes.json"), read(source)) == read(comparison),
              "Inconsistent supplementary measurement")
        receipt["comparison"] = sha(comparison)
    save(SUPPLEMENT/"confirmed"/(kind+".json"), receipt, verify)
    print("Verified both Cube replay receipts", kind, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=tuple(REPORT))
    cli.add_argument("log", type=Path)
    cli.add_argument("--verify", action="store_true")
    options = cli.parse_args()
    confirm(options.kind, options.log, options.verify)
