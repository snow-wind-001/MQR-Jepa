"""Post-control forecast audit on the same Reacher poses and issued commands.

Alternate commands are prediction probes with a single factual measurement.
They are never scored as counterfactual real trajectories. No new actor runs.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_intact_conditioning as forecast
from analysis import mqr_jepa_reacher_native as paired
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_features import spectrum, unpack
from experiments import mqr_jepa_intact_eval as e1

MESA = paired.native.camera.OUTPUT
NATIVE = paired.native.DEV
OUTPUT = NATIVE/"conditioning.json"


def errors(hypotheses: dict[str, np.ndarray], measurement: np.ndarray,
           native_measurement: np.ndarray) -> dict:
    """Score all hypotheses on a single aligned [B,D] panel, with no dropped observations."""
    check(measurement.ndim == 2 and min(measurement.shape) > 0 and native_measurement.shape == measurement.shape
          and "executed" in hypotheses and "persistence" in hypotheses and
          all(x.shape == measurement.shape and np.isfinite(x).all()
              for x in (*hypotheses.values(), measurement, native_measurement)), "Invalid common forecast panel")
    values = {k: np.square(x-measurement).mean(1) for k, x in hypotheses.items()}
    actual = values["executed"]
    return dict(n=len(measurement), spectrum=spectrum(measurement),
                native_mse=np.square(measurement-native_measurement).mean(1).tolist(),
                hypotheses={k: dict(mse=y.tolist(), mean=float(y.mean()), executed_better=int((actual < y).sum()),
                                    equal=int((actual == y).sum())) for k, y in values.items()})


def inputs(folder: Path, summary: dict, seed: int, name: str) -> dict:
    path = folder/f"dev-reacher-s{seed}-e{paired.camera.DRAW}-{name}.json"
    check(e1.sha256_file(path) == summary["inputs"]["file_sha256"][path.name], "Changed input rollout")
    return read(path)


@torch.inference_mode()
def compare(model, seed: int, mesa: dict, native: dict) -> dict:
    raw = inputs(MESA, mesa, seed, "identity")
    new = inputs(NATIVE, native, seed, "identity")
    a, b = raw["trace"], new["trace"]
    slots = a["solver_calls"][1]["slots"]
    check(slots == b["solver_calls"][1]["slots"] == native["common"][str(seed)]["live_slots"]
          and a["initial_blocks"] == b["initial_blocks"] and raw["starts"] == new["starts"]
          and a["identity_latents"][0] == b["identity_latents"][0]
          and a["first_plan_executed_sha256"] == b["first_plan_executed_sha256"],
          "Different commands or forecasts")
    first = unpack(a["identity_latents"][0], raw["n_eval"])
    blocks = torch.from_numpy(forecast.initial_blocks(raw)).to("cuda")
    z = torch.as_tensor(first[:, 0], device="cuda", dtype=torch.float32)
    predictions = {"persistence": first[slots, 0]}
    replay_error = None
    for name, action in forecast.variants(blocks).items():
        path = forecast.replay(model, z, action).cpu().numpy().astype(float)
        if name == "executed":
            replay_error = float(np.max(abs(path-first[:, 2:])))
            check(np.allclose(path, first[:, 2:], rtol=2.e-5, atol=1.e-5), "Executed trajectory drift")
        predictions[name] = path[slots, -1]
    measured = {"mesa_raw": unpack(a["identity_latents"][1], len(slots)),
                "native_raw": unpack(b["identity_latents"][1], len(slots))}
    for prefix, folder, facts, methods in (
            ("mesa", MESA, mesa, ("local", "spatial", "stale", "center", "rotation", "reverse", "sum")),
            ("native", NATIVE, native, ("local",))):
        for name in methods:
            item = inputs(folder, facts, seed, name)["trace"]
            check(item["control_latents"][0] == a["identity_latents"][0]
                  and item["solver_calls"][1]["slots"] == slots, "Post-intervention selection")
            measured[prefix+"_"+name] = unpack(item["control_latents"][1], len(slots))
    target = measured["native_raw"][:, 0]
    check(all(np.array_equal(v[:, 1], measured["native_raw"][:, 1]) for v in measured.values()),
          "Goal encoding differs between renderers")
    rows = {k: errors(predictions, values[:, 0], target) for k, values in measured.items()}
    return dict(slots=slots, starts=[raw["starts"][i] for i in slots],
                max_replay_error=replay_error, command_digest=digest(blocks.cpu().numpy()),
                views=rows)


def summarize(records: dict) -> dict:
    """Pool only factual survivors. The same source may occur under several weights."""
    rows = list(records.values())
    check(rows and all(set(r["views"]) == set(rows[0]["views"]) for r in rows), "Incomplete views")
    result = {}
    for name in rows[0]["views"]:
        data = [r["views"][name] for r in rows]
        keys = list(data[0]["hypotheses"])
        result[name] = dict(n=sum(d["n"] for d in data),
                            mse_to_native=float(np.mean(np.concatenate([d["native_mse"] for d in data]))),
                            mse={k: float(np.mean(np.concatenate(
                                [d["hypotheses"][k]["mse"] for d in data]))) for k in keys},
                            executed_better={k: sum(d["hypotheses"][k]["executed_better"] for d in data)
                                             for k in keys})
    return result


def collect() -> dict:
    gpu = e1.bind_gpu()
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    a, b = MESA/"camera_control.json", NATIVE/"native_control.json"
    mesa, native = read(a), read(b)
    check(native["reference"] == e1.sha256_file(a) and native["scope"] == "paired_reacher_renderer_development"
          and native["native_audit"] == e1.sha256_file(Path(paired.__file__)), "Unverified pair")
    records = {}
    for s in TRAIN:
        policy = e1.checkpoint(e1.DEFAULT_HOME, "reacher", s)
        expected = inputs(MESA, mesa, s, "direct")
        check(expected["physical_gpu_uuid"] == gpu and e1.sha256_file(e1.DEFAULT_HOME/"checkpoints"/policy)
              == expected["checkpoint"]["sha256"], "Different hardware or weight")
        model = swm.wm.utils.load_pretrained(policy).eval().requires_grad_(False).to("cuda")
        with sdpa_kernel_context("math"):
            records[str(s)] = compare(model, s, mesa, native)
        del model
    paths = (Path(__file__), Path(forecast.__file__), paired.native.backend.PROTOCOL, a, b)
    return dict(scope="posthoc_factual_only", sources={p.name: e1.sha256_file(p) for p in paths},
                gpu=gpu, by_weight=records, summary=summarize(records))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = collect()
    if args.verify or OUTPUT.exists():
        check(read(OUTPUT) == data, "Different action-conditioning diagnostics")
    else:
        e1.write_json(OUTPUT, data)
    for name, record in data["summary"].items():
        print(name, record["n"], record["mse_to_native"], record["mse"])


if __name__ == "__main__":
    main()
