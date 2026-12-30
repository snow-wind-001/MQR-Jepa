"""Learn only from previous Direct batches, saving every plan before each update."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc
from experiments import mqr_jepa_signed_control as old
from mqr.jepa import signed_stream as stream

CACHE = enc.HOME/"cache/pusht-signed-stream"
OUTPUT = frames.OUT/"signed_stream_plans.json"
ARMS = ("frozen", *stream.RULES, "support")
PROTOCOL = ROOT/"analysis/mqr_jepa_signed_stream_protocol.md"
FIELDS = ("start", "goal", "path", "commands", "slots")


def versions() -> dict:
    files = (Path(__file__), Path(stream.__file__), PROTOCOL, enc.OUTPUT, old.OUTPUT, old.regression.OUTPUT,
             Path(old.__file__), ROOT/"mqr/jepa/signed_control.py", ROOT/"mqr/jepa/arrival_memory.py",
             ROOT/"analysis/mqr_jepa_late_control.py", ROOT/"analysis/mqr_jepa_actor_control.py",
             ROOT/"analysis/mqr_jepa_intact_recovery.py")
    return {str(f.resolve().relative_to(ROOT)): e1.sha256_file(f) for f in files}


def source(key: str, meta: dict) -> dict:
    """Open only solver inputs/outputs, never additional encoded measurements or contact."""
    with np.load(enc.CACHE/(key+".npz"), allow_pickle=False) as f:
        values = {k: f[k] for k in FIELDS}
    check(all(digest(x) == meta["sha256"][k] for k, x in values.items()), "Unexpected solver data")
    return values


def batches(inputs: dict):
    """Each stream is one independent checkpoint and panel in strictly ascending draw order."""
    for panel in ("validation", "replication"):
        for weight in TRAIN:
            keys = sorted([k for k, r in inputs.items() if r["panel"] == panel and r["weight"] == weight],
                          key=lambda k: inputs[k]["draw"])
            check(len(keys) == len({inputs[k]["draw"] for k in keys}) == 6, "Incorrect batch partition")
            yield panel, weight, keys


def load(key: str, hashes: dict) -> dict:
    with np.load(CACHE/(key+".npz"), allow_pickle=False) as f:
        values = {k: f[k] for k in f.files}
    check({k: digest(v) for k, v in values.items()} == hashes, "Different committed stream plans")
    return values


def snapshot(book: stream.BatchReader) -> dict:
    result = {}
    for name, s in book.streams.items():
        tensors = [x.cpu().numpy() for x in (s.fit.gram, s.fit.rhs) if x is not None]
        result[name] = dict(used_batches=s.batches, measured=s.real_rows, imagined=s.imagined_rows,
                            statistic_bytes=s.statistic_bytes, statistics=[digest(x) for x in tensors])
    return result


@torch.no_grad()
def issue(heads: dict, key: str, meta: dict) -> tuple[dict, stream.FirstSolve]:
    """No route back to a learning object until all batch commands are returned."""
    data = source(key, meta)
    slots, physical = old.before(key, data, meta)
    z, path, goal, u, indices = [torch.as_tensor(t, device="cuda:0") for t in
                                 (data["start"], data["path"][:100], data["goal"][100:], physical, slots)]
    scale = float(np.sqrt(np.mean(np.square(meta["scaler"][1]))))
    batch = stream.FirstSolve(z[:100], path, u[:100], indices, z[100:], scale)
    x = z[100:].double()-z[indices].double()
    w0 = x.new_zeros(x.shape[1], 2)
    weights = torch.stack([w0 if heads[k] is None else heads[k] for k in ARMS])
    prediction = torch.stack([x@w for w in weights])
    changed = torch.stack([stream.calibrate(heads[k], z[100:], goal, u[100:], scale) for k in ARMS])
    check(torch.equal(changed[0], u[100:]) and (changed[:, :, :10] == u[100:, :10]).all() and
          (changed.double()-u[100:]).norm(dim=-1).max() <= scale+1.e-6, "Invalid or premature adjustment")
    result = dict(physical=changed.cpu().numpy(), slots=slots, heads=weights.cpu().numpy(),
                  available=np.array([heads[m] is not None for m in ARMS]), estimates=prediction.cpu().numpy())
    check(all(np.isfinite(t).all() for t in result.values()), "Nonfinite stream plans")
    return result, batch


def main(verify: bool) -> None:
    gpu = e1.bind_gpu()
    setup = versions()
    inputs, parent = old.regression.prior.inputs()
    fit, earlier = read(old.regression.OUTPUT), read(old.OUTPUT)
    check(fit["code"] == old.regression.versions() and fit["gpu"] == gpu and fit["fork"] and
          earlier["code"] == old.versions() and parent == read(old.regression.prior.OUTPUT)["inputs"],
          "Changed old regression")
    CACHE.mkdir(parents=True, exist_ok=True)
    panels = {}
    for panel, weight, keys in batches(inputs):
        book = stream.BatchReader()
        support = torch.tensor(fit["heads"][str(weight)]["main"]["coefficients"],
                               device="cuda:0", dtype=torch.float64)
        for number, key in enumerate(keys):
            # Freeze all head matrices before opening the current images.
            state = snapshot(book)
            heads = {"frozen": None, **book.begin(number), "support": support}
            arrays, evidence = issue(heads, key, inputs[key])
            baseline = old.load(key, earlier["panels"][key]["arrays"])
            check(np.array_equal(arrays["physical"][-1], baseline["physical"][old.ARMS.index("fixed_15")]),
                  "Static support control changed")
            if not number:
                check(not arrays["available"][:-1].any() and
                      (arrays["physical"][:-1] == arrays["physical"][0]).all(), "Non-cold first decision")
            hashes = {k: digest(v) for k, v in arrays.items()}
            path = CACHE/(key+".npz")
            if verify or path.exists():
                load(key, hashes)
            else:
                with path.open("xb") as handle:
                    np.savez_compressed(handle, **arrays)
            # Only after the whole batch has durable pre-update predictions and commands.
            book.commit(number, evidence)
            post = snapshot(book)
            check(post["random_sign"]["statistics"][0] == post["ring"]["statistics"][0],
                  "Action sign interfered with Gram")
            panels[key] = dict(arrays=hashes, weight=weight, draw=inputs[key]["draw"], panel=panel,
                               replanned=len(arrays["slots"]), batch=number, before=state, after=post)
            print("Scheduled stream", key, flush=True)
    check(len(panels) == 36 and setup == versions(), "Missing or changed stream entry")
    result = dict(scope="development_causal_stream", code=setup, gpu=gpu, arms=list(ARMS),
                  configuration={k: asdict(v) for k, v in stream.RULES.items()}, panels=panels)
    frames.save(OUTPUT, result, verify)
    print("Checked stream plans", len(panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    main(args.verify)
