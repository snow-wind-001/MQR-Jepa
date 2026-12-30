"""Fit physical diagnostic probes on held-out PushT sources. No features feed the controller."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_predictor_forecasts as scored
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from mqr.jepa import content_probe as probe

parent, fit, clips = scored.run, scored.fit, scored.clips
e1 = parent.e1
PROTOCOL = ROOT/"analysis/mqr_jepa_predictor_probe_protocol.md"
OUT = clips.OUT/"probes"
CACHE = clips.CACHE/"probes"
MODELS = ("frozen", "multi_ring", "multi_ring_reset", "multi_ring_swap", "multi_gru",
          "multi_commuting", "multi_sum", "multi_linear")
NAMES = ("cls", "projected")


def sources() -> dict:
    files = (Path(__file__), Path(probe.__file__), Path(scored.__file__), Path(scored.metric.__file__),
             PROTOCOL, ROOT/"test_mqr_jepa_predictor_probe.py", ROOT/"analysis/mqr_jepa_predictor_probe.py",
             scored.OUTPUT, parent.OUT)
    return {**parent.versions(), **{str(f.relative_to(ROOT)): e1.sha256_file(f) for f in files}}


def receipts() -> tuple:
    panels, raw, design = parent.training()
    forecast, results = read(parent.OUT), read(scored.OUTPUT)
    check(forecast["code"] == parent.versions() and forecast["sources"] == design["windows"][4480:]
          and set(forecast["panels"]) == set(results["weights"]) == set(map(str, TRAIN))
          and all(e1.sha256_file(ROOT/p) == v for p,v in results["inputs"].items()), "Changed score sources")
    return panels["weights"], forecast["panels"], raw


def inputs(weight: int, panel: dict, settled: dict, representation: str) -> tuple:
    check(representation in NAMES, "Unexpected feature column")
    axis = NAMES.index(representation)
    support, actual = [scored.features(weight, panel, key)[axis] for key in ("probe", "evaluation")]
    sequences = {"actual": actual}
    if representation == "projected":
        for name in MODELS:
            path = scored.readback(weight, name, settled)
            check(np.array_equal(path["projected"], actual), "Unexpected representation shift")
            sequences[name] = np.concatenate([actual[:, :1], path["roll"]], 1)
    return support, sequences


def path(label: str) -> Path:
    return CACHE/(label+".npz")


def cuda(data: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(data, device=fit.DEVICE, dtype=torch.float64)


def schema(gpu: str) -> dict:
    return dict(gpu=gpu, models=list(MODELS), controls=list(NAMES), code=sources(),
                modes=list(probe.MODES), kernels=list(probe.KERNELS), probe=384, diagnostic=372)


@torch.no_grad()
def run(verify: bool) -> None:
    gpu = fit.bind()
    panels, forecast, raw = receipts()
    spec = schema(gpu)
    clips.save(OUT/"design.json", spec, verify)
    y = cuda(scored.target("probe", raw)[:, 1:])
    records = {}
    for w in TRAIN:
        for view in NAMES:
            src, samples = inputs(w, panels[str(w)], forecast[str(w)], view)
            check(src.shape == (384, 8, 192) and all(a.shape == (372, 8, 192) for a in samples.values()),
                  "Wrong features or split")
            for mode in probe.MODES:
                x = probe.design(cuda(src), mode)
                for kernel in probe.KERNELS:
                    label = f"{w}-{view}-{mode}-{kernel}"
                    head = probe.Probe.fit(x, y, kernel)
                    output = {}
                    for name, sequence in samples.items():
                        u = probe.design(cuda(sequence), mode)
                        values = head.predict(u)
                        output[name] = values[:, :, 0].cpu().numpy()
                        if name == "actual":
                            output["shifted_labels"] = values[:, :, 1].cpu().numpy()
                            if mode != "frame":
                                for group in ("same", "wrong"):
                                    variant = probe.design(cuda(sequence), mode, previous=group)
                                    output[group] = head.predict(variant)[:, :, 0].cpu().numpy()
                    check(all(np.isfinite(q).all() for q in output.values()), "Invalid physical prediction")
                    records[label] = dict(coefficients=digest(head.coefficients.cpu().numpy()),
                                          forecasts=fit.retain(path(label), output, verify))
                    del head, values
                    print("Checked diagnostic reader", label, "peak_MB",
                          int(torch.cuda.max_memory_allocated()//2**20), flush=True)
    check(schema(gpu) == spec and len(records) == 54, "Changed probe scope")
    clips.save(OUT/"predictions.json", dict(design=e1.sha256_file(OUT/"design.json"), records=records), verify)
    print("Verified probe predictions", len(records))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--verify", action="store_true")
    run(args.parse_args().verify)
