"""Verify real PushT frames and timestamps, then replay with native LeWM.rollout."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_erasure_data as audit
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_real_lewm as run


def layout(lengths: np.ndarray, pilot: bool) -> dict:
    """Rebuild every legal consecutive window independently of the submitted split."""
    limit = 8 if pilot else len(lengths)
    starts, frames = [], []
    base = 0
    for episode, length in enumerate(lengths[:limit]):
        for t in range(0, int(length), 25):
            if t + 50 < length:
                starts.append((episode, t))
                frames.append(np.arange(base+t, base+t+51, 5))
        base += length
    return dict(starts=np.asarray(starts), frames=np.stack(frames))


def clips(table: dict, pilot: int) -> None:
    import pyarrow.parquet as pq
    base = run.assets.BASE
    meta = pq.read_table(base / run.assets.EPISODES, columns=["length"])
    length = meta["length"].to_numpy().astype(np.int64)
    expected = layout(length, bool(pilot))
    check(set(table) == set(run.COMMON) and all(np.array_equal(v, table[k]) for k, v in expected.items()),
          "State or incorrect clips in supplied data")
    source = pq.read_table(base / run.assets.DATA, columns=["episode_index", "frame_index", "action"])
    ids = np.repeat(np.arange(len(length)), length)
    t = np.arange(len(ids)) - np.repeat(np.r_[0, np.cumsum(length)[:-1]], length)
    check(np.array_equal(ids, source["episode_index"].to_numpy())
          and np.array_equal(t, source["frame_index"].to_numpy()), "Unexpected time axis")
    raw = np.array(source["action"].to_pylist(), dtype=np.float64)[:, :2].copy()
    fit = raw[ids < 80]
    stats = np.stack((fit.mean(0), fit.std(0)))
    index = table["frames"][:, 0:1] + np.arange(50)
    actions = ((raw[index] - stats[0]) / stats[1]).reshape(-1, 10, 10).astype("f")
    check(len(fit) == 16910 and np.array_equal(stats, table["statistics"])
          and np.array_equal(actions, table["actions"])
          and (ids[index] == table["starts"][:, :1]).all(), "Wrong action units or transition")


def visual(net, table: dict, view: str, spec: dict, pilot: int) -> tuple[np.ndarray, dict]:
    rows, where = np.unique(table["frames"].ravel(), return_inverse=True)
    rgb = run.real.decode(run.assets.BASE / run.assets.VIEWS[view], rows)
    if not pilot:
        for split, (lo, hi) in run.real.SPLITS.items():
            starts = table["starts"][:, 0]
            which = np.unique(table["frames"][(starts >= lo) & (starts < hi)])
            panel = rgb[np.searchsorted(rows, which)]
            record = read(run.real.DEFAULT_DIR / f"{split}-{view}-s0.json")
            check(record["revision"] == run.assets.REVISION and record["view"] == view
                  and record["rgb"] == [digest(panel[i:i+run.real.BATCH])
                                       for i in range(0, len(panel), run.real.BATCH)],
                  "RGB changed from original INTACT experiment")
    chunks = [rgb[j:j+128] for j in range(0, len(rows), 128)]
    check(spec["blocks"] == [digest(x) for x in chunks], "RGB does not match submission")
    encoded = np.concatenate([audit.independent(net, x) for x in chunks])
    return encoded[where.reshape(-1, 11)], dict(unique=len(rows), batches=len(chunks))


def replay(net, past: torch.Tensor, controls: torch.Tensor) -> tuple:
    """Match the published rollout and project each observed one-step forecast separately."""
    batch = len(past)
    session = {"pixels": past.new_zeros((batch, 1, 3, 1)), "emb": past[:, None, 3:6].contiguous()}
    output = net.rollout(session, controls[:, None, 3:].contiguous())["predicted_emb"][:, 0, 3:]
    priors = []
    for t in range(1, 6):
        a = net.action_encoder(controls[:, max(0, t-3):t])
        h = net.predictor(past[:, max(0, t-3):t], a)
        priors.append(net.pred_proj(h.flatten(0, 1)).reshape(batch, -1, 192)[:, -1])
    return torch.stack(priors, 1), output


@torch.inference_mode()
def main() -> None:
    from stable_worldmodel.wm.utils import load_pretrained
    args = run.options()
    gpu = run.visual.setup()
    folder, cache = run.paths(args.pilot)
    record = signed(folder / "submitted.json")
    table = run.archive.retrieve(cache / "clips.npz", record["arrays"])
    check(read(folder / "design.json") == run.design(args.pilot, gpu, table)
          and record["design"] == sha(folder / "design.json") and set(record["videos"]) == set(run.VIEWS),
          "Stale configuration")
    clips(table, args.pilot)
    net = load_pretrained(str(run.WEIGHTS / "weights.pt")).eval().requires_grad_(False).to("cuda:0")
    reports = {}
    for view, spec in record["videos"].items():
        data = run.archive.retrieve(cache / (view + ".npz"), spec["arrays"])
        z, details = visual(net, table, view, spec, args.pilot)
        check(set(data) == {"z", "prior", "rollout"} and np.array_equal(data["z"], z),
              "Different frozen encoding")
        for j in range(0, len(z), 128):
            rows = slice(j, j + 128)
            x = torch.as_tensor(z[rows, :6].copy(), device="cuda:0")
            u = torch.as_tensor(table["actions"][rows], device="cuda:0")
            h, y = replay(net, x, u)
            check(np.array_equal(h.cpu().numpy(), data["prior"][rows])
                  and np.array_equal(y.cpu().numpy(), data["rollout"][rows]), "Wrong public rollout")
            # A late command may not change any committed earlier forecast.
            changed = u.clone()
            changed[:, 9] += 1.
            a, b = replay(net, x, changed)
            check(torch.equal(h, a) and torch.equal(y[:, :-1], b[:, :-1])
                  and not torch.equal(y[:, -1], b[:, -1]), "Command timing error")
        reports[view] = details
        print("Verified LeWM video", view, details["unique"], flush=True)
    run.seal(folder / "audit.json", dict(submitted=sha(folder / "submitted.json"), views=reports,
                                         windows=len(table["starts"])), args.verify)


if __name__ == "__main__":
    main()
