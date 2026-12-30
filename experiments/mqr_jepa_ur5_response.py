"""Submit each four-episode UR5 command-response forecast before loading its recorded displacement."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_predictor_fusion as storage
from experiments import mqr_jepa_real_pusht_assets as assets
from experiments import mqr_jepa_rgb_content as receipt
from mqr.jepa import actuator_response as temporal
from mqr.jepa import motor_memory

sha = storage.e1.sha256_file
OUT = ROOT / "analysis/results/mqr_jepa_v4/route_a/real_pusht/response"
CACHE = storage.e1.DEFAULT_HOME / "cache/real-pusht/response"
PRIMARY = "ring3_online"


def folders(pilot: bool) -> tuple:
    return (CACHE / "pilot", CACHE / "pilot") if pilot else (OUT, CACHE / "live")


def design(gpu: str) -> dict:
    files = (Path(__file__), Path(assets.__file__), Path(storage.__file__), Path(temporal.__file__),
             Path(motor_memory.__file__), Path(receipt.__file__), ROOT / "analysis/mqr_jepa_ur5_response.py",
             ROOT / "analysis/mqr_jepa_ur5_response_protocol.md", ROOT / "test_mqr_jepa_ur5_response.py")
    for key in (assets.EPISODES, assets.DATA):
        assets.verify(assets.BASE / key, key)
    return dict(gpu=gpu, code={str(k.relative_to(ROOT)): sha(k) for k in files},
                poses=assets.FILES[assets.DATA][1], episodes=assets.FILES[assets.EPISODES][1],
                methods=list(temporal.METHODS), primary=PRIMARY, horizons=list(temporal.LAGS),
                ridge=.001, support=80, batch=4, episodes_total=136)


def blocks(pilot: bool) -> tuple[int, list[int]]:
    return (12, [12]) if pilot else (80, list(range(80, 136, 4)))


def read_field(first: int, stop: int, field: str) -> list[np.ndarray]:
    """Read a single type of measurement from contiguous whole episodes."""
    import pyarrow.parquet as pq

    check(0 <= first < stop <= 136 and field in {"action", "observation.state"}, "Unexpected UR5 rows")
    table = pq.read_table(assets.BASE / assets.DATA, columns=["episode_index", "frame_index", "timestamp", field],
                          filters=[("episode_index", ">=", first), ("episode_index", "<", stop)])
    ids = table["episode_index"].to_numpy()
    frames = table["frame_index"].to_numpy()
    lengths = np.bincount(ids - first, minlength=stop - first)
    starts = np.cumsum(np.r_[0, lengths])
    x = np.asarray(table[field].to_pylist(), dtype=np.float64)
    check(len(lengths) == stop - first and min(lengths) > 25
          and np.array_equal(ids, np.repeat(np.arange(first, stop), lengths))
          and np.array_equal(frames, np.arange(len(ids)) - starts[ids - first])
          and (np.abs(table["timestamp"].to_numpy()*10 - frames) < .01).all()
          and x.shape == (len(ids), 7 if field == "action" else 8) and np.isfinite(x).all()
          and not x[:, 2:].any(), "Incorrect UR5 alignment")
    return [x[a:b, :2].copy() for a, b in zip(starts[:-1], starts[1:], strict=True)]


def padded(items: list[np.ndarray]) -> torch.Tensor:
    values = torch.nn.utils.rnn.pad_sequence([torch.from_numpy(v) for v in items], batch_first=True)
    return values.to(storage.DEVICE)


def commands(first: int, end: int) -> temporal.Commands:
    u = [v[:-1] for v in read_field(first, end, "action")]
    return temporal.Commands(padded(u), torch.tensor(list(map(len, u)), device=storage.DEVICE))


def labels(first: int, end: int, query: temporal.Commands) -> torch.Tensor:
    values = [np.diff(v, axis=0) for v in read_field(first, end, "observation.state")]
    check(list(map(len, values)) == query.lengths.tolist(), "Missing sensor samples")
    return padded(values)


def pack(weights: dict) -> dict:
    return {k: v.cpu().numpy() for k, v in weights.items()}


@torch.inference_mode()
def submit(args) -> None:
    gpu = storage.bind()
    spec = design(gpu)
    out, cache = folders(args.pilot)
    storage.clips.save(out / "design.json", spec, args.verify)
    print("Locked UR5 response", sha(out / "design.json"), flush=True)
    n, sequence = blocks(args.pilot)
    past = commands(0, n)
    student = temporal.Response(past, labels(0, n, past))
    result = dict(design=sha(out / "design.json"), support=student.support, blocks={})
    for i in sequence:
        q = commands(i, i+4)
        array = pack(student.weights())
        forecasts = student.predict(q)
        for name, values in forecasts.items():
            for h, v in values.items():
                check(v.shape == (int(q.mask(h).sum()), 2) and torch.isfinite(v).all(), "Bad displacement")
                array[f"{name}_{h}"] = v.cpu().numpy()
        # This commitment and the full model before the reveal are recorded before any pose access.
        submitted = storage.retain(cache / f"{i}.npz", array, args.verify)
        info = dict(lengths=q.lengths.tolist(), requests=digest(q.u.cpu().numpy()), arrays=submitted)
        storage.clips.save(out / f"batch-{i}.json", info, args.verify)
        update = student.reveal(labels(i, i + 4, q))
        result["blocks"][str(i)] = dict(commit=sha(out / f"batch-{i}.json"), update=update,
                                        next={k: digest(v) for k, v in pack(student.weights()).items()})
        print("Submitted UR5 response", i, flush=True)
    storage.retain(cache / "final.npz", pack(student.weights()), args.verify)
    check(spec == design(gpu), "Changed recording or experiment")
    receipt.seal(out / "submitted.json", result, args.verify)
    print("Verified UR5 response", len(sequence), len(temporal.METHODS), flush=True)


def options() -> argparse.Namespace:
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--verify", action="store_true")
    return cli.parse_args()


if __name__ == "__main__":
    submit(options())
