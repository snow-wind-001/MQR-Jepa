"""Independently replay every forecast via the explicit transformer token queue."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import signed, sha
from experiments import mqr_jepa_window_cache as run


def split_check(lengths: np.ndarray, rows: np.ndarray, cut: int, pilot: bool) -> dict:
    """Check every absolute index and ensure that no video crosses the split."""
    starts = np.r_[0, lengths.cumsum()]
    episodes = np.searchsorted(starts, rows[:, 1], side="right")-1
    accessible = np.flatnonzero(lengths >= 56)
    train, test = set(episodes[:cut]), set(episodes[cut:])
    check(np.array_equal(episodes, rows[:, 0]) and set(accessible) == train | test
          and not train.intersection(test) and len(test) == len(rows)-cut == (8 if pilot else 512)
          and np.all(rows[:, 1]+55 < starts[episodes+1])
          and len(set(rows[:, 1])) == len(rows), "Crossed video or repeated source")
    order = accessible if pilot else np.random.default_rng(371631).permutation(accessible)
    check(set(order[cut-len(rows):]) == test and (not pilot or len(train) == 24), "Wrong check videos")
    count = np.bincount(episodes, minlength=len(lengths))
    check(all(count[e] == (1 if pilot or e in test else min(16, lengths[e]-55)) for e in accessible),
          "Unexpected exposure")
    return dict(train_videos=len(train), check_videos=len(test))


def explicit(net, images: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Use raw encoder, predictor and projection calls, with no forecast helper."""
    queue = [images[:, 0]]
    commands, output = [], []
    for t, row in enumerate(actions.unbind(1)):
        commands.append(row)
        slots = torch.stack(queue[-3:], 1)
        encoded = net.action_encoder(torch.stack(commands[-3:], 1))
        p = net.predictor(slots, encoded)
        y = net.pred_proj(p.flatten(0, 1)).view_as(slots)[:, -1]
        queue.append(y if t else images[:, 1])
        output.append(y)
    return torch.stack(output, 1)


@torch.inference_mode()
def main() -> None:
    args = run.options()
    cfg, x, rows = run.table(args.pilot, run.data.setup())
    folder, cache = run.paths(args.pilot)
    record = signed(folder/"submitted.json")
    check(record["design"] == sha(folder/"design.json") and read(folder/"design.json") == cfg
          and set(record["items"]) == set(cfg["models"]), "Different cache")
    batch = run.archive.retrieve(cache/"indices.npz", {"episodes":cfg["schedule"]})["episodes"]
    check(np.array_equal(batch, rows), "Changed sources")
    result = split_check(x["lengths"], rows, cfg["train"], bool(args.pilot))
    for seed, expected in record["items"].items():
        path = folder/(seed+".json")
        item = signed(path)
        check(sha(path) == expected and item["design"] == record["design"] and item["seed"] == int(seed),
              "Wrong weights")
        p = run.archive.retrieve(cache/(seed+".npz"), item["arrays"])["prior"]
        net = run.twin.restore(int(seed), 2 if args.pilot else 0)
        check(p.shape == (len(rows), 11, 192) and p.dtype == np.float32, "Invalid horizon layout")
        for start in range(0, len(rows), 512):
            ids = rows[start:start+512, 1]
            q = torch.as_tensor(np.stack([x["z"][ids+k] for k in (0, 5)], 1), device="cuda:0")
            a = np.stack([x["actions"][ids+k] for k in range(55)], 1)
            u = torch.as_tensor(a.reshape(len(ids), 11, 10), device=q.device)
            pred = explicit(net, q, u)
            check(np.array_equal(pred.cpu().numpy(), p[start:start+512]), "Autoregression mismatch")
            if start == 0:
                altered = u.clone()
                altered[:, -1] *= -1.
                other = run.forecast(net, q, altered)
                check(torch.equal(other[:, :-1], pred[:, :-1]) and not torch.equal(other[:, -1], pred[:, -1]),
                      "Noncausal forecasts or no control sensitivity")
        check(digest(p) == item["arrays"]["prior"], "Changed predictions")
        print("Reconstructed window forecasts", seed, len(rows), flush=True)
    result.update(source=sha(folder/"submitted.json"), rows=len(rows))
    run.seal(folder/"audit.json", result, args.verify)


if __name__ == "__main__":
    main()
