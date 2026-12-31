"""Small GPU fit for JEPA wrist-turn ranking on actual RGB-D release observations."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mqr.jepa.letter_control import outcome
from mqr.jepa.letter_predictor import FITS, TurnModel
from mqr.jepa.letter_scene import LETTERS

OUTPUT = ROOT / "analysis/results/mqr_jepa_v4/letters"


def samples(path: Path, device: str) -> tuple[torch.Tensor, ...]:
    """Use all available post-release images, including bad turns and poor grips."""
    rows = json.loads(path.read_text())["rows"]
    moves = [m for r in rows for m in r["moves"] if m["outcome"] is not None]
    x = np.array([m["x"] for m in moves])
    a = np.array([[m["applied"]] for m in moves])
    y = np.stack([outcome(LETTERS.index(m["letter"]), m["outcome"][2]) for m in moves])
    return tuple(torch.as_tensor(t, device=device, dtype=torch.float32) for t in (x, a, y))


@torch.no_grad()
def check(model: TurnModel, dev: tuple[torch.Tensor, ...]) -> dict:
    model.eval()
    x, a, y = dev
    z, m = model.history(x)
    _, target = model.world.encode(y)
    pred = model.world.predict_next(z, m, a)
    chosen, _ = model.plan(x)
    # The geometric diagnostic is not used by the fit or checkpoint selection.
    angle = (pred[:, 0] - y[:, 0]).abs().rad2deg()
    return dict(latent_l1=float((pred - target).abs().mean()),
                median_abs_deg=float(angle.median()), mean_abs_deg=float(angle.mean()),
                median_vs_rigid_deg=float((chosen + x[:, 1, 0]).abs().median().rad2deg()),
                yaw_std=float(target[:, 0].std()), memory_std=float(m.std(dim=0).mean()))


def train(kind: str, train_set: tuple, dev: tuple, folder: Path,
          steps: int, seed: int, device: str) -> dict:
    torch.manual_seed(seed)
    model = TurnModel(kind).to(device)
    params = [w for w in model.parameters() if w.requires_grad]
    opt = torch.optim.AdamW(params, lr=.003, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=.000035)
    curve = {"0": check(model, dev)}
    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = model.loss(*train_set)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 2.)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == steps:
            curve[str(step)] = dict(loss=float(loss.detach()), **check(model, dev))
            print(kind, step, curve[str(step)], flush=True)
    path = folder / f"turn_{kind}.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, **{k: v.cpu().numpy() for k, v in model.state_dict().items()})
    return dict(parameters=sum(p.numel() for p in params),
                weight_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), curve=curve)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--source", type=Path, default=OUTPUT)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--seed", type=int, default=73031)
    args = p.parse_args()
    uuid = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=uuid",
                                    "--format=csv,noheader"], text=True).strip()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        p.error("Set CUDA_VISIBLE_DEVICES to the physical GPU 0 UUID")
    device = "cuda:0"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    files = [args.source / f"{s}_explore.json" for s in ("train", "dev")]
    data, dev = [samples(f, device) for f in files]
    log = dict(train=len(data[0]), dev=len(dev[0]), steps=args.steps, seed=args.seed,
               gpu=uuid, torch=str(torch.__version__),
               inputs={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    print(log, flush=True)
    for kind in FITS:
        log[kind] = train(kind, data, dev, args.output, args.steps, args.seed, device)
    with (args.output / "training.json").open("x") as f:
        json.dump(log, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
