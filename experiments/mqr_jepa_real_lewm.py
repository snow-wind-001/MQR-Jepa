"""Extract strictly causal public LeWM predictions from the real PushT videos."""
from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_lewm_cem import libs
from analysis.mqr_jepa_temporal_counts import BASE, sha, signed
from experiments import mqr_jepa_erasure_data as visual
from experiments import mqr_jepa_real_pusht as real

assets, archive, seal = real.assets, visual.room.archive, visual.seal
OUT = BASE / "real_pusht/lewm"
CACHE = real.DEFAULT_DIR / "lewm"
WEIGHTS = visual.HOME / "lewm/pusht"
REV = "22b330c28c27ead4bfd1888615af1340e3fe9052"
CHECKPOINT = "48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607"
VIEWS = tuple(assets.VIEWS)
COMMON = ("starts", "frames", "actions", "statistics")
N = 128


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.pilot < 0:
        p.error("Wiring trial numbers are positive")
    return args


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        dest = CACHE / f"trial{pilot}"
        return dest, dest / "arrays"
    return OUT / "data", CACHE / "data"


def release() -> dict:
    info = read(WEIGHTS / "receipt.json")
    check(info["repo"] == "quentinll/lewm-pusht" and info["revision"] == REV
          and sha(WEIGHTS / "weights.pt") == CHECKPOINT
          and sha(WEIGHTS / "config.json") == visual.CONFIG
          and all(sha(WEIGHTS / k) == v["sha256"] for k, v in info["files"].items()),
          "Incorrect PushT model or release")
    return info


def model() -> torch.nn.Module:
    from hydra.utils import instantiate
    release()
    net = instantiate(read(WEIGHTS / "config.json"))
    params = torch.load(WEIGHTS / "weights.pt", weights_only=True, map_location="cpu")
    check(len(params) == 303 and sum(p.numel() for p in net.parameters()) == 18034478,
          "Unexpected network size")
    net.load_state_dict(params, strict=True)
    return net.eval().requires_grad_(False).to("cuda:0")


def windows(pilot: int) -> dict:
    """Discard all physical fields before constructing any model inputs."""
    parts = []
    for split in (("support",) if pilot else real.SPLITS):
        source = real.inputs(assets.BASE, split)
        if parts:
            check(np.array_equal(source["statistics"], parts[0]["statistics"]), "Changed scaling")
        parts.append({k: source[k] for k in COMMON})
    table = {"statistics": parts[0]["statistics"]}
    for k in COMMON[:-1]:
        table[k] = np.concatenate([part[k] for part in parts])
    if pilot:
        mask = table["starts"][:, 0] < 8
        for k in COMMON[:-1]:
            table[k] = table[k][mask]
    check(len(table["starts"]) > 0 and (pilot or len(table["starts"]) == 909), "Unexpected length")
    return table


def design(pilot: int, gpu: str, table: dict) -> dict:
    files = [Path(__file__), Path(real.__file__), Path(assets.__file__), Path(visual.__file__),
             ROOT / "analysis/mqr_jepa_real_lewm.py", ROOT / "test_mqr_jepa_real_lewm.py",
             ROOT / "analysis/mqr_jepa_real_lewm_protocol.md",
             ROOT / "analysis/mqr_jepa_erasure_data.py", Path(archive.__file__)]
    for filename in assets.FILES:
        assets.verify(assets.BASE / filename, filename)
    tools = {k: version(k) for k in ("torch", "transformers", "stable-worldmodel", "stable-pretraining",
                                       "numpy", "pyarrow")}
    tools["ffmpeg"] = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    return dict(release=release(), data=assets.REVISION, gpu=gpu, pilot=pilot, views=list(VIEWS),
                files={k: v[1] for k, v in assets.FILES.items()}, libs=libs(), versions=tools,
                code={str(p.relative_to(ROOT)): sha(p) for p in files},
                inputs={k: digest(table[k]) for k in COMMON}, batch=N)


def priors(net: torch.nn.Module, past: torch.Tensor, executed: torch.Tensor) -> torch.Tensor:
    """One-block predictions using only past [B,6,192] and applied [B,5,10]."""
    if past.shape != (len(past), 6, 192) or executed.shape != (len(past), 5, 10):
        raise ValueError("Five observed transitions required")
    out = []
    for i in range(5):
        t = slice(max(i - 2, 0), i + 1)
        out.append(net.predict(past[:, t], net.action_encoder(executed[:, t]))[:, -1])
    return torch.stack(out, 1)


def imagine(net: torch.nn.Module, past: torch.Tensor, executed: torch.Tensor,
            commands: torch.Tensor) -> torch.Tensor:
    """Closed to future images, with five conditional action blocks [B,5,10]."""
    if (past.shape != (len(past), 6, 192) or executed.shape != (len(past), 5, 10)
            or commands.shape != executed.shape):
        raise ValueError("Invalid LeWM history or horizon")
    history = list(past[:, -3:].unbind(1))
    actions = torch.cat((executed[:, -2:], commands), 1)
    enc = net.action_encoder(actions)
    for i in range(5):
        tokens = torch.stack(history[-3:], 1)
        history.append(net.predict(tokens, enc[:, i:i+3])[:, -1])
    return torch.stack(history[-5:], 1)


def extract(net, table: dict, view: str) -> tuple[dict, list]:
    rows, index = np.unique(table["frames"].ravel(), return_inverse=True)
    rgb = real.decode(assets.BASE / assets.VIEWS[view], rows)
    batch = [rgb[j:j+visual.BATCH] for j in range(0, len(rgb), visual.BATCH)]
    z = np.concatenate([visual.encode(net, x) for x in batch])[index.reshape(table["frames"].shape)]
    hashes = [digest(x) for x in batch]
    history, future = [], []
    for j in range(0, len(z), N):
        now = torch.as_tensor(z[j:j+N, :6].copy(), device="cuda:0")
        u = torch.as_tensor(table["actions"][j:j+N], device="cuda:0")
        history.append(priors(net, now, u[:, :5]).cpu().numpy())
        future.append(imagine(net, now, u[:, :5], u[:, 5:]).cpu().numpy())
    arrays = dict(z=z, prior=np.concatenate(history), rollout=np.concatenate(future))
    check(all(np.isfinite(v).all() for v in arrays.values()), "Invalid LeWM outputs")
    return arrays, hashes


@torch.inference_mode()
def main() -> None:
    args = options()
    gpu = visual.setup()
    folder, cache = paths(args.pilot)
    table = windows(args.pilot)
    cfg = design(args.pilot, gpu, table)
    seal(folder / "design.json", cfg, False)
    net = model()
    sig = archive.retain(cache / "clips.npz", table, args.verify)
    submissions = {}
    for view in VIEWS:
        arrays, blocks = extract(net, table, view)
        sigs = archive.retain(cache / (view + ".npz"), arrays, args.verify)
        submissions[view] = dict(arrays=sigs, blocks=blocks)
        print("Submitted LeWM video", view, len(table["starts"]), flush=True)
    check(cfg == design(args.pilot, gpu, table), "Changed sources")
    seal(folder / "submitted.json", dict(design=sha(folder / "design.json"), arrays=sig,
                                          videos=submissions), args.verify)


if __name__ == "__main__":
    main()
