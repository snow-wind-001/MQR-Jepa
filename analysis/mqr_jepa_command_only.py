"""Control for the information in already-planned commands in a same-scene retrieval test."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis import mqr_jepa_motion_channel as ref
from experiments import mqr_jepa_motion_channel as study

OUTPUT = study.frames.OUT/"command_only.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_command_only_protocol.md"
NAMES = ("frozen", "joint_ring", "channel_ring", "channel_raw", "preserve", "fifo", "no_feedback",
         "hold", "command_lift", "command_minimum", "imagined_lift")


def scales(inputs: dict, weight: int, w: np.ndarray, lift: np.ndarray) -> tuple[float, float, int]:
    """Normalize both distance components from real within-plan support pairs."""
    rows = []
    for key, meta in sorted(inputs.items()):
        if meta["weight"] != weight or meta["panel"] != "source":
            continue
        data = study.enc.load(key, meta)
        z = np.concatenate((data["start"][:, None], data["observed"]), 1).astype(float)
        for j in range(1, 6):
            ok = z[data["valid"][:, j-1]]
            rows.append((ok[:, j:j+1]-ok[:, :j]).reshape(-1, z.shape[-1]))
    x = np.concatenate(rows)
    u = x@w
    return float(np.square(u).sum(1).mean()), float(np.square(x-u@lift).sum(1).mean()), len(x)


@torch.no_grad()
def measure(key: str, meta: dict, packet: dict, model, scale: tuple) -> tuple[dict, dict]:
    data = study.enc.load(key, meta)
    base = packet["channels"][str(meta["weight"])]
    w = np.asarray(base["covariance"]["w"])
    lift = np.asarray(base["covariance"]["lift"])
    inverse = np.asarray(base["euclidean"]["lift"])
    slots, issued = study.signed.before(key, data, meta)
    n = len(slots)
    start = data["start"][100:].astype(float)
    raw = data["path"][100:].astype(float)
    a = issued[100:].reshape(n, 5, 5, 2).astype(float).sum(axis=2).cumsum(1)
    with np.load(study.CACHE/(key+".npz"), allow_pickle=False) as f:
        table = {k: f[k] for k in ("forecast", "target", "action")}
    info = packet["records"][key]
    check(all(digest(t) == info["arrays"][k] for k, t in table.items()), "Changed channel cache")
    idx = [ref.ARMS.index(m) for m in NAMES[:-4]]
    extra = [np.zeros_like(raw), a@lift, a@inverse, (raw-start[:, None])@w@lift]
    z = np.concatenate((table["forecast"][:, :, idx],
                        (np.stack(extra, 2)+start[:, None, None]).astype(np.float32)), 2)
    check(np.array_equal(z[:, :, 0], data["path"][100:]), "Changed original forecast")
    device = study.metric.DEVICE
    current = torch.as_tensor(z, device=device)
    cmd, g = [torch.as_tensor(data[k][100:], device=device) for k in ("commands", "goal")]
    act = [study.prior.actor(model, current[:, j].transpose(0, 1), g, cmd[:, j], j+1)
           for j in range(4)]
    action = torch.stack(act, dim=2).permute(1, 2, 0, 3).cpu().numpy()
    err = float(np.abs(action[:, :, :len(idx)]-table["action"][:, :, idx]).max())
    check(err < 1.e-5, "Original actors changed")
    row = read(study.frames.DEV/study.frames.PANELS[meta["panel"]][0]/f"{key}-identity.json")
    steps = np.asarray(row["trace"]["live_steps"])[slots]
    live, full = steps[:, None] > np.arange(30, 50, 5), steps == 50
    x = z[full].astype(float)-start[full, None, None]
    y = np.concatenate((start[full, None], data["observed"][100:][full]), 1).astype(float)-start[full, None]
    s, t = x@w, y@w
    m, r = x-s@lift, y-t@lift
    motor, residual, _ = scale
    join = lambda u, v: np.concatenate((u/np.sqrt(motor), v/np.sqrt(residual)), -1)
    # Two independent evaluations of the normalized squared distances.
    l, h = join(s, m), join(t, r)
    separate = (np.square(s[:, :, :, None]-t[:, None, None]).sum(-1)/motor+
                np.square(m[:, :, :, None]-r[:, None, None]).sum(-1)/residual)
    check(np.allclose(separate, np.square(l[:, :, :, None]-h[:, None, None]).sum(-1),
                      atol=1.e-10, rtol=1.e-12), "Metric normalization differs")
    scores = dict(temporal=ref.times(x, y), balanced=ref.times(l, h), motor=ref.times(s, t),
                  residual=ref.times(m, r), action=np.square(action[live].astype(float)-
                  table["target"][live, None]).mean(-1), endpoint=np.square(x[:, -1]-y[:, -1, None]).mean(-1))
    record = dict(n=int(full.sum()), active=int(live.sum()), error=err, predicted=digest(z), actions=digest(action),
                  scores={k: digest(v) for k, v in scores.items()})
    return record, scores


def run(verify: bool) -> None:
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    gpu = study.e1.bind_gpu()
    packet, checked = read(study.OUTPUT), read(ref.OUTPUT)
    check(packet["code"] == study.versions() and checked["parent"] == study.e1.sha256_file(study.OUTPUT)
          and checked["code"] == study.e1.sha256_file(Path(ref.__file__)) and packet["gpu"] == gpu,
          "Missing independent check")
    inputs = study.prior.inputs()[0]
    rows, norms, groups = {}, {}, {label: {} for label in study.motion.PANELS}
    with sdpa_kernel_context("math"):
        for weight in TRAIN:
            w = str(weight)
            base = packet["channels"][w]["covariance"]
            norm = scales(inputs, weight, np.asarray(base["w"]), np.asarray(base["lift"]))
            norms[w] = list(norm)
            ckpt = study.e1.checkpoint(study.enc.HOME, "pusht", weight)
            sha = study.e1.sha256_file(study.enc.HOME/"checkpoints"/ckpt)
            model = swm.wm.utils.load_pretrained(ckpt).requires_grad_(False).eval().to(study.metric.DEVICE)
            for label in groups:
                scores = []
                for key, meta in sorted(inputs.items()):
                    if meta["weight"] == weight and meta["panel"] == label:
                        check(meta["checkpoint"] == sha, "Changed checkpoint")
                        rows[key], s = measure(key, meta, packet, model, norm)
                        scores.append(s)
                check(len(scores) == 6, "Missing split")
                means = {k: dict(zip(NAMES, np.concatenate([r[k] for r in scores]).mean(0).tolist(), strict=True))
                         for k in scores[0]}
                old = packet["panels"][label]["weights"][w]["scores"]
                check(all(abs(means[k][m]-old[k][m]) < 1.e-6 for k in ("action", "endpoint", "temporal")
                          for m in NAMES[:-4]), "Reference does not match")
                groups[label][w] = means
            del model
            gc.collect()
            torch.cuda.empty_cache()
    summary = {p: {k: {m: float(np.mean([g[str(w)][k][m] for w in TRAIN])) for m in NAMES}
                   for k in g["0"]} for p, g in groups.items()}
    check(set(rows) == set(packet["records"]), "Incomplete comparison")
    data = dict(code=study.e1.sha256_file(Path(__file__)), protocol=study.e1.sha256_file(PROTOCOL),
                inputs=study.e1.sha256_file(ref.OUTPUT), gpu=gpu, records=rows, scales=norms,
                weights=groups, macro=summary)
    study.frames.save(OUTPUT, data, verify)
    print("Checked command-only comparison", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
