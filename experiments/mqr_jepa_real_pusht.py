"""Extract image-only frozen INTACT forecasts for offline real PushT tests."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_real_pusht_assets as assets
from experiments.mqr_jepa_intact_history import BATCH, forecast

PROTOCOL = ROOT / "analysis/mqr_jepa_real_pusht_protocol.md"
SPLITS = {"support": (0, 80), "validation": (80, 104), "test": (104, 136)}
COUNTS = {"support": 558, "validation": 147, "test": 204}
DEFAULT_DIR = e1.DEFAULT_HOME / "cache/real-pusht"
DEFAULT_RESULTS = ROOT / "analysis/results/mqr_jepa_v4/route_a/real_pusht"


def windows(lengths: np.ndarray, bounds: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return [N,2] episode/local starts and [N,51] global indices."""
    lo, hi = bounds
    check(lengths.ndim == 1 and np.issubdtype(lengths.dtype, np.integer)
          and min(lengths) > 0 and 0 <= lo < hi <= len(lengths), "Invalid lengths or split")
    offsets = np.cumsum(np.r_[0, lengths])
    starts = np.array([(e, t) for e in range(lo, hi) for t in range(0, lengths[e]-50, 25)])
    check(len(starts) and len(np.unique(starts[:, 0])) == hi-lo, "An episode has no complete window")
    idx = (offsets[starts[:, 0]] + starts[:, 1])[:, None] + np.arange(51)
    check((idx[:, -1] < offsets[starts[:, 0]+1]).all(), "Window crosses trajectory")
    return starts, idx


def inputs(root: Path, split: str) -> dict[str, np.ndarray]:
    """Standardize raw [N,50,2] commands using support only. State is score-only."""
    import pyarrow.parquet as pq

    for k in (assets.DATA, assets.EPISODES, "meta/info.json"):
        assets.verify(root/k, k)
    fields = ["episode_index", "dataset_from_index", "dataset_to_index", "length"]
    for view in assets.VIEWS:
        fields.extend(f"videos/observation.images.{view}/{part}_timestamp" for part in ("from", "to"))
    ep = pq.read_table(root/assets.EPISODES, columns=fields)
    length = ep["length"].to_numpy().astype(np.int64)
    offset = np.cumsum(np.r_[0, length])
    check(len(length) == 136 and offset[-1] == 27808 and offset[80] == 16910
          and np.array_equal(ep["episode_index"].to_numpy(), np.arange(136)), "Trajectory metadata")
    for side, src in (("from", offset[:-1]), ("to", offset[1:])):
        check(np.array_equal(ep[f"dataset_{side}_index"].to_numpy(), src), "Index boundary")
        for view in assets.VIEWS:
            key = f"videos/observation.images.{view}/{side}_timestamp"
            check(np.abs(ep[key].to_numpy()*10-src).max() < .01, "Episode video timestamp")
    starts, idx = windows(length, SPLITS[split])
    stop = int(offset[SPLITS[split][1]])
    cols = ["index", "episode_index", "frame_index", "timestamp", "action", "observation.state"]
    tab = pq.read_table(root/assets.DATA, columns=cols).slice(0, stop)
    first = np.arange(stop)
    ids = np.repeat(np.arange(len(length)), length)[:stop]
    frame = first-offset[ids]
    check(len(idx) == COUNTS[split] and np.array_equal(tab["index"].to_numpy(), first)
          and np.array_equal(tab["episode_index"].to_numpy(), ids)
          and np.array_equal(tab["frame_index"].to_numpy(), frame)
          and np.abs(tab["timestamp"].to_numpy()*10-frame).max() < .01, "Recorded index mismatch")
    cmd = np.asarray(tab["action"].to_pylist(), dtype=np.float64)
    state = np.asarray(tab["observation.state"].to_pylist(), dtype=np.float64)
    check(cmd.shape == (stop, 7) and state.shape == (stop, 8) and np.isfinite(cmd).all()
          and np.isfinite(state).all(), "Bad recording")
    train = cmd[:offset[80], :2]
    mu, scale = train.mean(0), train.std(0)
    check((scale > 0).all(), "Constant support action")
    raw = cmd[idx[:, :50], :2]
    u = ((raw-mu)/scale).reshape(len(raw), 10, 10).astype(np.float32)
    return dict(starts=starts, frames=idx[:, ::5], actions=u, raw=raw,
                statistics=np.stack((mu, scale)), score_state=state[idx[:, ::5], :2])


def decode(path: Path, rows: np.ndarray) -> np.ndarray:
    """Read requested ascending unique frame indices up to the split endpoint."""
    check(rows.ndim == 1 and len(rows) and rows[0] >= 0 and rows[-1] < 27808
          and np.all(np.diff(rows) > 0), "Expected ordered frame offsets")
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,time_base,nb_frames:packet=pts,dts",
        "-of", "json", str(path)])
    meta = json.loads(probe)
    s, = meta["streams"]
    check((s["codec_name"], s["width"], s["height"], s["r_frame_rate"], s["time_base"],
           int(s["nb_frames"])) == ("av1", 320, 240, "10/1", "1/10240", 27808)
          and len(meta["packets"]) == 27808
          and all(p["pts"] == p["dts"] == 1024*i for i,p in enumerate(meta["packets"])),
          "Video timestamp gap or reorder")
    out = np.empty((len(rows), 224, 224, 3), np.uint8)
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-xerror", "-c:v", "libaom-av1",
           "-threads", "4", "-i", str(path), "-frames:v", str(rows[-1]+1),
           "-vf", "scale=224:224:flags=bilinear", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    count = 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for t in range(rows[-1]+1):
            packet = proc.stdout.read(out[0].nbytes)
            check(len(packet) == out[0].nbytes, f"Missing video frame {t}")
            if t == rows[count]:
                out[count] = np.frombuffer(packet, np.uint8).reshape(out.shape[1:])
                count += 1
        check(proc.stdout.read(1) == b"" and proc.wait() == 0 and count == len(rows), "Decode error")
    return out


def negative_commands(actions: np.ndarray, stats: np.ndarray, ids: np.ndarray) -> dict[str, np.ndarray]:
    """Diagnostic only. Use a different episode's commands or physical zeros."""
    idx = np.roll(np.arange(len(ids)), int(np.max(np.unique(ids, return_counts=True)[1])))
    check((ids != ids[idx]).all(), "Invalid command permutation")
    swapped, zero = actions.copy(), actions.copy()
    swapped[:, 5:] = actions[idx, 5:]
    zero[:, 5:] = np.tile(-stats[0]/stats[1], 5)
    return {"wrong":swapped, "zero":zero}


@torch.inference_mode()
def conditional(model, past: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Three-frame rollout with [B,6,D] prefix, returning five predicted blocks."""
    z = past[:, -3:]
    h = torch.cat([u[:, 3:5], torch.zeros_like(u[:, :1])], 1)
    for t in range(5, 10):
        z, h = model.rollout_one_step(z, u[:, t], h, 3)
    return z[:, 3:]


def dependencies() -> dict[str, str]:
    files = [Path(__file__), Path(assets.__file__), PROTOCOL, ROOT/"experiments/mqr_jepa_intact_history.py"]
    return {**{k:v for k,v in e1.runtime_hashes().items() if k.endswith(".py")},
            **{p.name:e1.sha256_file(p) for p in files}}


def save_or_verify(path: Path, arrays: dict, meta: dict, verify: bool) -> None:
    """Never silently replace an earlier extraction."""
    check(all(np.isfinite(v).all() for v in arrays.values()), "Nonfinite forecast")
    meta["arrays"] = {k:digest(v) for k,v in arrays.items()}
    receipt = path.with_suffix(".json")
    if verify or path.exists() or receipt.exists():
        check(read(receipt) == meta, "Forecast receipt changed")
        with np.load(path, allow_pickle=False) as saved:
            check(set(saved.files) == set(arrays) and all(np.array_equal(saved[k], v) for k,v in arrays.items()),
                  "Prediction replay mismatch")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            np.savez_compressed(out, **arrays)
        e1.write_json(receipt, meta)
    print(path.name, meta["arrays"]["z"][:16], "verified" if verify else "ready", flush=True)


def collect(home: Path, directory: Path, views: list[str], splits: list[str], verify: bool,
            selection: str | None) -> None:
    gpu = e1.bind_gpu()
    import eval as upstream
    from hydra import compose, initialize_config_dir
    from sdpa_policy import sdpa_kernel_context
    import stable_worldmodel as swm

    check(Path(upstream.__file__).resolve() == e1.REFERENCE/"eval.py", "Missing released model code")
    with initialize_config_dir(version_base=None, config_dir=str(e1.REFERENCE/"config/eval")):
        cfg = compose(config_name="pusht", overrides=[f"cache_dir={home}"])
    processor = swm.policy.BasePolicy(transform={"pixels":upstream.img_transform(cfg)})
    models = {}
    for seed in TRAIN:
        policy = e1.checkpoint(home, "pusht", seed)
        net = swm.wm.utils.load_pretrained(policy).requires_grad_(False).eval().to("cuda")
        models[seed] = (net, e1.sha256_file(home/"checkpoints"/policy))
    versions = {k:importlib.metadata.version(k) for k in ("torch", "numpy", "stable-worldmodel", "pyarrow")}
    versions["ffmpeg"] = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    root = home/"real-pusht"
    for split in splits:
        args = inputs(root, split)
        wrong = negative_commands(args["actions"], args["statistics"], args["starts"][:, 0])
        rows, where = np.unique(args["frames"].ravel(), return_inverse=True)
        where = where.reshape(args["frames"].shape)
        for view in views:
            video = assets.VIEWS[view]
            assets.verify(root/video, video)
            print(split, view, len(rows), "unique frames", flush=True)
            rgb = decode(root/video, rows)
            # Upstream encoders in eval mode process each frame independently.
            # Only the prefix of each window is passed to the rollout functions.
            rgb_hash = [digest(rgb[i:i+BATCH]) for i in range(0, len(rgb), BATCH)]
            with torch.inference_mode(), sdpa_kernel_context("math"):
                encoded = {s:[] for s in TRAIN}
                for i in range(0, len(rgb), BATCH):
                    x = processor._prepare_info({"pixels":rgb[i:i+BATCH,None]})["pixels"].to("cuda")
                    for seed,(model,_) in models.items():
                        encoded[seed].append(model.encode({"pixels":x})["emb"][:, -1].cpu().numpy())
                for seed,(model,weight) in models.items():
                    z = np.concatenate(encoded[seed])[where]
                    check(z.shape == (len(where), 11, 192), "Unexpected embedding size")
                    preds = {k:[] for k in ("one_step", "cold", "context", *wrong.keys())}
                    for i in range(0, len(z), BATCH):
                        sl = slice(i, i+BATCH)
                        past = torch.as_tensor(z[sl, :6], device="cuda")
                        u = torch.as_tensor(args["actions"][sl], device="cuda")
                        out = forecast(model, past, u)
                        if i == 0:
                            check(torch.equal(conditional(model, past, u), out["context"]),
                                  "Diagnostic rollout differs from original")
                        for name, command in wrong.items():
                            out[name] = conditional(model, past, torch.as_tensor(command[sl], device="cuda"))
                        for k,v in out.items():
                            preds[k].append(v.cpu().numpy())
                    arrays = dict(**args, z=z, **{k:np.concatenate(v) for k,v in preds.items()})
                    meta = dict(train_seed=seed, split=split, view=view, versions=versions,
                                revision=assets.REVISION, video_sha256=assets.FILES[video][1],
                                weight_sha256=weight, rgb=rgb_hash, physical_gpu=gpu,
                                source=dependencies(), selection=selection if split == "test" else None)
                    save_or_verify(directory/f"{split}-{view}-s{seed}.npz", arrays, meta, verify)
            del rgb


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path, default=e1.DEFAULT_HOME)
    p.add_argument("--out", type=Path, default=DEFAULT_DIR)
    p.add_argument("--views", choices=assets.VIEWS, nargs="+", default=list(assets.VIEWS))
    p.add_argument("--splits", choices=SPLITS, nargs="+", default=["support", "validation"])
    p.add_argument("--verify", action="store_true")
    p.add_argument("--selection")
    p.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = p.parse_args()
    if "test" in args.splits:
        from analysis.mqr_jepa_real_pusht import require_selection
        require_selection(args.results, args.out, args.selection)
    os.environ.update(STABLEWM_HOME=str(args.home.resolve()), HF_HUB_OFFLINE="1", SDL_VIDEODRIVER="dummy")
    collect(args.home.resolve(), args.out, args.views, args.splits, args.verify, args.selection)


if __name__ == "__main__":
    main()
