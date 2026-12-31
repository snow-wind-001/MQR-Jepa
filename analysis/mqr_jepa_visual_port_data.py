"""Audit video allowlists, frame indices and every frozen Reacher prediction."""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_visual_port_data as run


def layout(spec: dict) -> None:
    earlier = run.previous.prior.BASE/"observations/design.json"
    old = read(earlier)["origins"]
    ref = run.native.OUT
    seen = set()
    for key in ("public", "dev"):
        seen.update(e for _, e, _ in read(ref/key/"design.json")["selection"])
    seen.update(e for _, e, _ in read(run.native.CACHE/"trial1/design.json")["selection"])
    for g in read(ref/"repeat/design.json")["batches"]:
        seen.update(e for _, e, _ in g["selection"])
    check(len(seen) == 603, "Duplicate planner recording")
    rng = np.random.default_rng(619503)
    for name, count in (("fit", 1527), ("dev", 1523)):
        rows = spec["layout"][name]
        if spec["pilot"]:
            ids = sorted(e for e, _ in run.previous.prior.approved(np.full(10000, 201))[0]["pilot"]
                         if e not in seen)
            expected = ids[:4]
            time = [0]*4
        else:
            ids = [e for k, batch in old.items() if k.startswith(name+"-") for e, _ in batch]
            check(len(set(ids)) == 1536, "Unrecognized source roster")
            expected = sorted(set(ids)-seen)
            check(len(expected) == count, "Missing training or diagnostic source")
            time = rng.integers(0, 151, count)
        check(np.array_equal(np.c_[expected, time], rows), "Wrong recording or time")
        seen.update(expected)


def inputs(f, pairs: list) -> tuple[np.ndarray, np.ndarray]:
    frames, controls = [], []
    for e, t in pairs:
        j = int(f["ep_offset"][e]) + t
        check(np.array_equal(f["step_idx"][j:j+51], np.arange(t, t+51))
              and np.all(f["ep_idx"][j:j+51] == e)
              and np.isnan(f["action"][201*e+200]).all(), "Misaligned action")
        frames.append(f["pixels"][j:j+51])
        controls.append(f["action"][j:j+50])
    return np.stack(frames), np.stack(controls)


def rebuild(net, rgb: np.ndarray, commands: np.ndarray, saved: dict, scale: list) -> None:
    """Read the projected CLS token directly and call the public single-frame rollout."""
    from torchvision.transforms import v2
    from sklearn.preprocessing import StandardScaler
    import stable_pretraining as spt
    n = len(rgb)
    pixels = torch.from_numpy(rgb).flatten(0, 1).permute(0, 3, 1, 2)
    transform = v2.Compose([v2.ToDtype(torch.float32, scale=True),
                            v2.Normalize(**spt.data.dataset_stats.ImageNet), v2.Resize(224)])
    codes = []
    for batch in pixels.split(128):
        x = torch.zeros(128, 3, 224, 224, dtype=torch.uint8)
        x[:len(batch)] = batch
        out = net.encoder(transform(x).cuda(), interpolate_pos_encoding=True)
        codes.append(net.projector(out.last_hidden_state[:, 0])[:len(batch)])
    z = torch.cat(codes).reshape(n, 51, 192)
    check(np.array_equal(z.cpu().numpy(), saved["codes"]), "Visual embedding changed")
    scaler = StandardScaler()
    scaler.mean_, scaler.scale_ = np.array(scale)
    scaler.n_features_in_ = 2
    u = scaler.transform(commands.reshape(-1, 2)).reshape(n, 10, 10)
    u = u[:, np.add.outer(np.arange(6), np.arange(5))].astype("f")
    past = z[:, np.arange(0, 30, 5)].reshape(n*6, 1, 1, 192)
    info = dict(pixels=past.new_empty(n*6, 1, 1, 1), emb=past)
    plan = torch.from_numpy(u).reshape(n*6, 1, 5, 10).cuda()
    p = net.rollout(info, plan)["predicted_emb"][:, 0, 1:].reshape(n, 6, 5, 192)
    check(np.array_equal(p.cpu().numpy(), saved["predictions"]), "Incorrect causal forecast")


@torch.inference_mode()
def main() -> None:
    from stable_worldmodel.wm.utils import load_pretrained
    args, gpu = run.previous.options(), run.visual.setup()
    root, cache = run.paths(args.pilot)
    src = signed(root/"submitted.json")
    cfg = read(root/"design.json")
    layout(cfg)
    net = load_pretrained(str(run.native.WEIGHTS/"weights.pt")).eval().requires_grad_(False).cuda()
    check(run.archive.hashes(net) == src["model"], "Different LeWM")
    checked = {}
    with h5py.File(run.native.DATA, "r", swmr=True, rdcc_nbytes=32 << 20) as f:
        check(cfg == run.design(f, args.pilot, gpu) and sha(root/"design.json") == src["design"],
              "Settings changed")
        for role in ("fit", "dev"):
            rows = cfg["layout"][role]
            for i in range(0, len(rows), 16):
                name = f"{role}-{i//16:03}"
                ref = root/"receipts"/(name+".json")
                path = root/"checks"/(name+".json")
                item = signed(ref)
                stamp = sha(ref)
                check(src["clips"][name] == stamp and item["name"] == name
                      and item["design"] == src["design"], "Different submission")
                ready = path.with_suffix(".verified.json") if args.verify else path
                if not (args.resume and ready.exists()):
                    x = run.archive.retrieve(cache/(name+".npz"), item["arrays"])
                    check(set(x) == {"commands", "codes", "predictions"}, "Unexpected field")
                    rgb, u = inputs(f, rows[i:i+16])
                    check(digest(rgb) == item["rgb"] and np.array_equal(u, x["commands"]),
                          "Incorrect RGB or command timing")
                    rebuild(net, rgb, u, x, cfg["scale"])
                    run.seal(path, dict(parent=stamp, n=len(u)), args.verify)
                    del x, rgb, u
                a = signed(path) if args.verify else read(path)
                check(a["parent"] == stamp and a["n"] == len(rows[i:i+16]), "Different check")
                checked[name] = sha(path)
                if args.pilot or not len(checked) % 16:
                    print("Verified frozen histories", name, flush=True)
    check(checked.keys() == src["clips"].keys(), "Unverified clips")
    run.seal(root/"audit.json", dict(submitted=sha(root/"submitted.json"), checks=checked,
                                    counts={k: len(v) for k, v in cfg["layout"].items()}), args.verify)


if __name__ == "__main__":
    main()
