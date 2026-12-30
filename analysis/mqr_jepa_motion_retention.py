"""Post-hoc geometric constraints on source-trained predictions, with real temporal negatives."""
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
from experiments import mqr_jepa_actor_metric as metric
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc
from mqr.jepa import motion_retention as geometry

OUTPUT = frames.OUT/"motion_retention.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_motion_retention_protocol.md"
BASES = ("joint_ring", "joint_scale", "joint_swap", "joint_sum", "joint_fifo", "joint_no_feedback")
NAMES = ("frozen", *(f"{m}_{g}" for g in geometry.METHODS for m in BASES))


def timings(pred: np.ndarray, real: np.ndarray, k: int) -> np.ndarray:
    """For the same episode only, compare each query against its six actual states."""
    dist = np.square(pred[:, :, None].astype(np.float64)-real[:, None]).mean(3)
    nearest = dist == dist.min(2, keepdims=True)
    counts = nearest.sum(2)
    bias = (nearest*np.arange(6)).sum(2)/counts-k
    movement = np.linalg.norm(pred.astype(np.float64)-real[:, :1], axis=2)
    reference = np.linalg.norm(real[:, k].astype(np.float64)-real[:, 0], axis=1)
    return np.stack([nearest[:, :, k]/counts, bias, bias < 0, bias > 0,
                     movement/np.maximum(reference[:, None], 1.e-10)], axis=2)


@torch.inference_mode()
def examine(model, key: str, item: dict, meta: dict) -> tuple[dict, dict]:
    with np.load(metric.CACHE/(key+".npz"), allow_pickle=False) as f:
        a = {k: f[k] for k in f.files}
    check({k: digest(v) for k, v in a.items()} == item["arrays"], "Different measurement record")
    data = enc.load(key, meta)
    device = next(model.parameters()).device

    def upload(x):
        return torch.as_tensor(x, device=device)

    changes, totals = {}, {}
    for k in range(1, 6):
        eligible = (a["plan"] == 1) & (a["k"] == k)
        ids = a["index"][eligible]
        actual = data["observed"][ids, k-1]
        start = upload(data["start"][ids])
        raw = upload(data["path"][ids, k-1])
        last = upload(data["path"][ids, k-2]) if k > 1 else start
        subjects = upload(a["forecast"][eligible][:, [metric.ARMS.index(m) for m in BASES]]).transpose(0, 1)
        corrections = [geometry.retain(start.expand_as(subjects), last.expand_as(subjects),
                                       raw.expand_as(subjects), subjects, g) for g in geometry.METHODS]
        z = torch.cat((raw[None], *corrections))
        target = upload(data["goal"][ids])
        u = upload(data["commands"][ids, k-1])
        action = metric.prior.actor(model, torch.cat((z, upload(actual)[None])), target, u, k)
        check(torch.isfinite(action).all(), "Nonfinite actor target")
        error = (action[:-1].double()-action[-1]).square().mean(-1).T.cpu().numpy()
        old = a["a_mse"][eligible][:, [metric.ARMS.index(m) for m in ("frozen", *BASES)]]
        check(np.allclose(error[:, :len(BASES)+1], old, atol=1.e-5, rtol=1.e-5),
              "Unrestricted metric failed to reproduce")
        pred = z.transpose(0, 1).cpu().numpy()
        visual = np.square(pred.astype(np.float64)-actual[:, None]).mean(-1)
        full = data["valid"][ids, -1]
        live = a["live"][eligible] & (k < 5)
        true = np.concatenate((data["start"][ids, None], data["observed"][ids]), axis=1)
        tscore = timings(pred[full], true[full], k)
        changes[str(k)] = dict(prediction=digest(pred), action=digest(error), timing=digest(tscore),
                               full=int(full.sum()), live=int(live.sum()), n=len(pred))
        totals.setdefault("time", []).append(tscore)
        if k == 5:
            totals.setdefault("terminal", []).append(visual)
            totals.setdefault("last", []).append(tscore[:, :, 0])
        else:
            totals.setdefault("motor", []).append(error[live])
            totals.setdefault("visual", []).append(visual[live])
    return changes, {k: np.concatenate(xs) for k, xs in totals.items()}


def aggregate(batches: list[dict]) -> dict:
    a = {s: np.concatenate([b[s] for b in batches]) for s in batches[0]}
    result = dict(n=len(a["terminal"]), actions=len(a["motor"]))
    check(len(a["time"]) == 5*result["n"], "Unmatched completion")
    for k in ("motor", "visual", "terminal", "last"):
        result[k] = dict(zip(NAMES, a[k].mean(0).tolist(), strict=True))
    for i, key in enumerate(("time", "bias", "earlier", "later", "relative_norm")):
        x = a["time"][:, :, i]
        value = np.median(x, axis=0) if i == 4 else x.mean(0)
        result[key] = dict(zip(NAMES, value.tolist(), strict=True))
    return result


def main(verify: bool) -> None:
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    gpu = e1.bind_gpu()
    prior = read(metric.OUTPUT)
    encoded = read(enc.OUTPUT)
    check(prior["setup"] == metric.version() and gpu == prior["gpu"], "Different reference")
    records, summary = {}, {}
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            path = e1.checkpoint(enc.HOME, "pusht", w)
            expected = e1.sha256_file(enc.HOME/"checkpoints"/path)
            model = swm.wm.utils.load_pretrained(path).eval().requires_grad_(False).to("cuda:0")
            for label in ("validation", "replication"):
                data = []
                for key, row in sorted(prior["panels"].items()):
                    if row["weight"] == w and row["panel"] == label:
                        meta = encoded["panels"][key]
                        check(meta["checkpoint"] == expected, "Wrong actor")
                        records[key], values = examine(model, key, row, meta)
                        data.append(values)
                check(len(data) == 6, "Incorrect number of draws")
                summary.setdefault(label, {})[str(w)] = aggregate(data)
                print("Retain", w, label, flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    macro = {}
    for label, weights in summary.items():
        macro[label] = {k: {m: float(np.mean([d[k][m] for d in weights.values()])) for m in NAMES}
                        for k in weights["0"] if k not in ("n", "actions")}
    check(len(records) == 36, "Incomplete diagnostic")
    frames.save(OUTPUT, dict(parent=e1.sha256_file(metric.OUTPUT), script=e1.sha256_file(Path(__file__)),
                             protocol=e1.sha256_file(PROTOCOL), code=e1.sha256_file(Path(geometry.__file__)),
                             scope="posthoc_development_only", names=list(NAMES),
                             gpu=gpu, panels=records, weights=summary, macro=macro), verify)
    print("Checked", len(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    main(parser.parse_args().verify)
