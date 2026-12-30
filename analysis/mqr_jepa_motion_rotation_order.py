"""Restore the trainer's numeric weight summation order after JSON key sorting."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_motion_rotation as original
from analysis.mqr_jepa_intact_audit import TRAIN, check, read


def audit() -> dict:
    """Use the bound independent audit unchanged, including its exact-equality check."""
    study = original.study
    stored = read(study.OUTPUT)
    differences = {}

    def numeric(path: Path) -> dict:
        data = read(path)
        if path != study.OUTPUT:
            return data
        for key, panel in data["panels"].items():
            rows = panel["weights"]
            table = {str(w): rows[str(w)] for w in TRAIN}
            panel["weights"] = table
            errors = {}
            for field in ("action", "endpoint", "temporal", "action_cosine"):
                def average(weights: dict, name: str) -> float:
                    return float(np.mean([r["scores"][field][name] for r in weights.values()]))
                errors[field] = max(abs(average(rows, m)-average(table, m)) for m in study.NAMES)
            differences[key] = errors
        check(data == stored, "Reordering changed a value")
        return data

    with patch.object(original, "read", numeric):
        result = original.audit()
    check(stored == read(study.OUTPUT), "Input modified during audit")
    result.update(order=list(TRAIN), order_effect=differences, ordering_code=study.e1.sha256_file(Path(__file__)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    result = audit()
    original.study.frames.save(original.OUTPUT, result, parser.parse_args().verify)
    print("Verified rotations with numeric weight order", len(result["records"]))
