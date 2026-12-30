"""Commit per-row camera decisions from frozen snapshots, before looking at any fork."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, read, digest
from experiments import mqr_jepa_camera_memory as base
from mqr.jepa import camera_consensus as rule

cm, data = base.cm, base.data
PROTOCOL = ROOT/"analysis/mqr_jepa_camera_consensus_protocol.md"
OUTPUT = data.OUT/"consensus.json"
CACHE = data.HOME/"cache/pusht-camera-consensus"


def versions() -> dict:
    files = (PROTOCOL, Path(__file__), Path(rule.__file__), ROOT/"test_mqr_jepa_camera_consensus.py",
             base.OUTPUT, Path(base.__file__))
    return {**base.versions(), **{str(p.relative_to(ROOT)): data.e1.sha256_file(p) for p in files}}


def load(tag: str, hashes: dict) -> dict:
    with np.load(CACHE/(tag+".npz"), allow_pickle=False) as handle:
        arrays = {k: handle[k] for k in handle.files}
    check({k: digest(v) for k, v in arrays.items()} == hashes, "Decision record changed")
    return arrays


@torch.no_grad()
def propose(stream: str, old: dict, keys: list, tables: dict, verify: bool) -> list:
    bank, w = None, None
    report = []
    for i, key in enumerate(keys):
        stored = old["decisions"][i]
        check(stored["input"] == key and (not i or stored["before"] == old["decisions"][i-1]["after"]),
              "Unmatched source or update")
        info = tables[key]
        feedback, appearance, cold = base.physical_input(data.load(key, info), np.array(info["scale"]), "cuda:0")
        if w is None:
            result = dict(physical=feedback.second[None].expand(len(rule.ARMS), -1, -1, -1))
        else:
            check(base.describe({"adaptive": bank})["adaptive"] == stored["before"]["adaptive"],
                  "Version drift before proposal")
            result = rule.decide(feedback, w, bank)
        tag = f"{stream}-{i:02d}"
        arrays = {k: x.cpu().numpy() for k, x in result.items()}
        check(all(np.isfinite(v).all() for v in arrays.values()), "Invalid selective readout")
        hashes = data.old.store(CACHE/(tag+".npz"), arrays, verify)
        report.append(dict(input=key, arrays=hashes, tag=tag))
        previous = base.load(tag, stored["arrays"])
        for method in ("frozen", "neutral", "instant", "bank", "symmetric"):
            check(np.array_equal(arrays["physical"][rule.ARMS.index(method)],
                                 previous["physical"][cm.ARMS.index(method)]), "Different original command")
        if w is None:
            heads = cm.fit_readouts(*cold)[0]
            w = heads["adaptive"]
            check(digest(w.cpu().numpy()) == old["heads"]["adaptive"], "Different first-batch readout")
            bank = cm.CameraBank.cold(appearance)
        else:
            check(np.array_equal(arrays["evidence"], previous["evidence"][:2]), "Different angular evidence")
            bank = bank.advance(cm.observe(result["evidence"][0], appearance))
        check(base.describe({"adaptive": bank})["adaptive"] == stored["after"]["adaptive"],
              "Wrong phase or appearance update")
    return report


def main(verify: bool) -> None:
    gpu = data.e1.bind_gpu()
    known = read(base.OUTPUT)
    check(known["code"] == base.versions() and known["gpu"] == gpu and known["schedules"] == base.SCHEDULES,
          "Unexpected camera experiment")
    tables = read(data.OUTPUT)["cells"]
    CACHE.mkdir(exist_ok=True, parents=True)
    design = versions()
    log = {}
    for w in TRAIN:
        for name, order in base.SCHEDULES.items():
            label = f"{name}-{w}"
            keys = base.observations(tables, w, order)
            log[label] = propose(label, known["streams"][label], keys, tables, verify)
            print("Committed camera consensus", label, flush=True)
    check(versions() == design and len(log) == 9, "Incomplete cascade")
    data.frames.save(OUTPUT, dict(code=design, streams=log, gpu=gpu, arms=list(rule.ARMS),
                                 routers=list(rule.ROUTERS)), verify)
    print("Checked 9 camera consensus decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    main(parser.parse_args().verify)
