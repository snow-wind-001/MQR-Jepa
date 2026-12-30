"""Verify held-fixed Direct, five temporal windows, and paired request geometry on each fit row."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_temporal_replan as ref
from analysis.mqr_jepa_intact_audit import TRAIN, TASKS, check, digest, read
from experiments import mqr_jepa_secant_inputs as run

sha, clips = run.sha, run.clips


def split_check(cfg: dict, lengths: np.ndarray) -> None:
    """Recreate source assignment without reusing the production sampling function."""
    task = cfg["task"]
    allowed = set.intersection(*(set(read(p)["splits"]["train"]) for p in run.manifests(task)))
    if task == "tworoom":
        from experiments.mqr_jepa_intact_stream import sample_stream
        allowed, _ = sample_stream(lengths, sorted(allowed), False)
        allowed = set(allowed)
    for group in read(run.CLEAR/(task+".json"))["manifests"].values():
        allowed -= set(row[0] for row in group["starts"])
    if task == "pusht":
        sources = read(clips.OUT/"clips.json")["windows"][:4096]
        check(all(e in allowed for e, t in sources), "PushT outside fit")
    else:
        sources = [[e, None] for e in sorted(allowed) if lengths[e] >= 26]
    rng = np.random.default_rng([97471, list(TASKS).index(task), 0])
    rows = [sources[i] for i in rng.permutation(len(sources))[:1936]]
    if task != "pusht":
        times = rng.integers(0, np.array([int(lengths[e])-25 for e,_ in rows]))
        rows = [[e, int(t)] for (e,_),t in zip(rows, times, strict=True)]
    check(len({r[0] for r in rows}) == 1936 and cfg["origins"] == (rows[1920:] if cfg["pilot"] else rows[:1920])
          and all(e in allowed and 0 <= t and t+25 < lengths[e] for e,t in rows), "Incorrect source selection")
    row = 0
    for part, size in (("pilot", 16),) if cfg["pilot"] else (("fit",960),("validation",192),("diagnostic",768)):
        for b in range(size//16):
            check(cfg["weights"][f"{part}-{b:03}"] == TRAIN[b % 3], "Imbalanced weights")
        row += size
    check(len(cfg["origins"]) == row == 16*len(cfg["weights"]), "Incomplete split")


def validate_pair(u: np.ndarray, axes: np.ndarray, patterns: np.ndarray,
                  values: np.ndarray, commands: np.ndarray, scale: np.ndarray) -> dict:
    """Check the unrounded request and each FP32 step of the actuator inverse separately."""
    n, d = len(u), scale.shape[1]
    check(u.shape == (n,5,5*d) and values.shape == (n,5,5,5*d)
          and commands.shape == (n,5,25,d) and np.array_equal(u, values[:, 0])
          and u.dtype == values.dtype == commands.dtype == np.float32
          and np.allclose((axes**2).sum(1), 1., rtol=0., atol=1.e-12)
          and np.all(patterns[:, -1] == 0) and np.all(patterns.sum(1) == 0)
          and np.all(np.abs(patterns[:, :4]) == 1) and np.all(patterns[:, 0] == 1)
          and np.isfinite(commands).all(), "Bad direction or nominal")
    physical = u.astype(float).reshape(n,5,5,d)
    for k in range(5):
        times = (np.ones_like(patterns) if k <= 2 else patterns)*[0, 1, -1, 1, -1][k]
        expected = physical + times[:, :, None, None]*(.12*axes[:, None, None, :])
        check(np.array_equal(expected.astype(np.float32).reshape(n,5,-1), values[:, k])
              and np.array_equal(ref.inverse(values[:, k], scale), commands[:, k]), "Unpaired commands")
    x = values.astype(float).reshape(n,5,25,d)
    even = max(abs(x[:, k]+x[:, k+1]-2*x[:, 0]).max() for k in (1,3))
    total = abs((x[:, 3:]-x[:, :1]).sum(2)).max()
    check(even < 2.e-6 and total < 2.e-5, "Rounding destroyed paired geometry")
    return dict(midpoint_twice=float(even), terminal_sum=float(total))


@torch.inference_mode()
def recurrence(model, start: np.ndarray, row: np.ndarray) -> np.ndarray:
    """Manually align the last three latent states with the three conditioning actions."""
    z = [torch.from_numpy(start)]
    actions = torch.from_numpy(row)
    for i in range(5):
        codes = model.action_encoder(actions[:, max(0,i-2):i+1].contiguous())
        z.append(model.predict(torch.stack(z[-3:], 1), codes)[:, -1])
    return torch.stack(z[1:], 1).numpy()


def confirm(model, archive, pre, starts: list, log: dict, data: dict, scale: np.ndarray) -> dict:
    x, goal = (ref.images(archive, starts, t) for t in (0,25))
    past = ref.history(archive, starts, scale.shape[1])
    check(log["pixels"] == digest(x) and log["target"] == digest(goal)
          and digest(past) == digest(data["history"]), "Image or causal history drift")
    inputs = ref.reconstruct(pre, x, goal, past, scale, log["inputs"])
    path, u = ref.actor(model, inputs)
    check(np.array_equal(path[:, 0], data["start"]) and np.array_equal(path[:, 1], data["goal"])
          and np.array_equal(path[:, 2:], data["paths"][:, 0])
          and [len(log["calls"][k]) for k in ("encoder","predictor","intent_actor","action_encoder")]
          == [2,5,5,11], "Initial actor or forecast drift")
    results = validate_pair(u, data["axis"], data["pattern"], data["requests"], data["commands"], scale)
    for k in range(5):
        pred = recurrence(model, path[:, 0], data["requests"][:, k])
        check(np.array_equal(pred, data["paths"][:, k]), "Incorrect conditional prediction")
    return results


def audit(args) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    task, pilot = args.task, args.pilot
    folder, cache = run.roots(task, pilot)
    source = folder/"submitted.json"
    cfg, book = read(folder/"design.json"), read(source)
    check(book["design"] == sha(folder/"design.json") and set(book["batches"]) == set(cfg["weights"])
          and (pilot or read(folder/"submitted.verified.json") == dict(record=sha(source))),
          "Unverified input proposals")
    output = dict(source=sha(source), batches={})
    pre, _ = ref.image.preprocess()
    with h5py.File(run.HOME/"datasets"/(TASKS[task]+".h5"), "r", swmr=True, rdcc_nbytes=64*2**20) as archive, \
            sdpa_kernel_context("math"):
        lengths = archive["ep_len"][:].ravel().astype(np.int64)
        check(cfg == run.design(task, pilot, lengths), "Wrong input manifest")
        split_check(cfg, lengths)
        axes, patterns = run.series(task, bool(pilot))
        for w in sorted(set(cfg["weights"].values())):
            with run.network(task, w) as model:
                for key, weight, s in run.batches(bool(pilot)):
                    if weight != w:
                        continue
                    row = book["batches"][key]
                    data = run.load(cache, key, row)
                    check(digest(data["axis"]) == digest(axes[s]) and digest(data["pattern"]) == digest(patterns[s]),
                          "Mismatched intervention")
                    output["batches"][key] = confirm(model, archive, pre, cfg["origins"][s], row["log"],
                                                     data, np.asarray(cfg["scale"]))
                    print("Rebuilt secant inputs", task, w, key, flush=True)
    check(set(output["batches"]) == set(book["batches"]) and cfg == run.design(task, pilot, lengths)
          and output["source"] == sha(source), "Incomplete or changed input record")
    path = folder/"audit.json"
    clips.save(path, output, args.verify)
    if args.verify:
        clips.save(folder/"audit.verified.json", dict(record=sha(path)), False)
    print("Verified independent secant inputs", task, len(output["batches"]), flush=True)


if __name__ == "__main__":
    audit(run.options(__doc__))
