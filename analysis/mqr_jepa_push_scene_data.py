"""Rebuild scene-isolated PushT examples, native LeWM rollouts and RGB supervision."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_region as single
from analysis import mqr_jepa_region_union as union
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_push_scene_data as run


def layout(spec: dict, book: dict, lengths: np.ndarray) -> dict:
    """Validate the allowlist, trial-only fitting examples and all five window clocks."""
    families = {e: j for e, j, n in book["inventory"]}
    used = {families[e] for part in ("dev", "public", "pilot") for e, *_ in book["samples"][part]["rows"]}
    check(used == set(book["roles"]["excluded"]), "Missing public or development group")
    rng = np.random.default_rng(538029)
    groups, first, rows = {}, {}, {}
    for part, n, count in zip(("fit", "calibration", "diagnostic"), (84, 12, 12), (1838, 265, 275), strict=True):
        episodes = sorted(book["allocated"][part])
        ids = {families[e] for e in episodes}
        check(len(ids) == n and len(set(episodes)) == len(episodes) == count and not ids & used
              and min(lengths[episodes]) >= 46, "Shared scenes, invalid clock or missing examples")
        used.update(ids)
        groups[part] = n
        times = rng.integers(lengths[episodes]-45)
        rows[part] = [[e, int(t)] for e, t in zip(episodes, times, strict=True)]
        if part == "fit":
            for e, t in rows[part]:
                first.setdefault(families[e], [e, t])
    controls = list(first.values())[:64]
    if spec["pilot"]:
        short = rows["fit"]
        rows = dict(fit=short[:15], calibration=short[15:17], diagnostic=short[17:19])
        controls = rows["fit"]
    check(rows == spec["layout"] and spec["controls"] == controls, "Changed sampling or RGB calibration")
    return {k: dict(clips=len(r), groups=len({families[e] for e, t in r}),
                    unique_clocks=len({(families[e], t+i) for e, t in r for i in range(0, 25, 5)}))
            for k, r in rows.items()}


def inputs(f, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    head = f["ep_offset"][:][rows[:, 0]] + rows[:, 1]
    frames, actions = [], []
    for (episode, offset), j in zip(rows, head, strict=True):
        check(np.all(f["episode_idx"][j:j+46] == episode) and
              np.array_equal(f["step_idx"][j:j+46], offset+np.arange(46)), "Broken episode timeline")
        frames.append(f["pixels"][j+np.arange(0, 46, 5)])
        actions.append(f["action"][j:j+45])
    return np.stack(frames), np.stack(actions)


def colors(rgb: np.ndarray, action: np.ndarray) -> np.ndarray:
    views = rgb[:, [0, 4, 9]]
    palette = single.palette(views)
    value = np.stack([single.reference(x, palette) for x in views.reshape(-1, 224, 224, 3)])
    x = value.reshape(-1, 3, 3, 9)
    change = np.diff(x[..., :2], axis=1)
    path = np.cumsum(action.astype(float), axis=1)
    u = np.stack([path[:, 19], path[:, -1]-path[:, 19]], axis=1)
    speed, corr = [], []
    for k in range(3):
        visible = x[:, 1:, k, 7]*x[:, :-1, k, 7] == 1
        d = change[:, :, k][visible]
        speed.append(np.median(np.linalg.norm(d, axis=-1)))
        corr.append(np.corrcoef(d.ravel(), u[visible].ravel())[0, 1])
    idx = np.argsort(-np.asarray(speed), kind="stable")[:2]
    return palette[sorted(idx, key=lambda j: -corr[j])]


def labels(rgb: np.ndarray, palette: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    moments, mask = [], []
    for frame in rgb.reshape(-1, 224, 224, 3):
        m = union.visual(frame, palette, "union")
        if len(moments) % 5 == 0:
            mask.append(m)
        moments.append([union.moments(binary) for binary in m])
    return np.array(moments).reshape(-1, 10, 2, 9), np.stack(mask).reshape(-1, 2, 2, 224, 224)


def windows(u: np.ndarray, scaler) -> np.ndarray:
    """The same standardized command is used in all overlapping windows."""
    a = scaler.transform(u.reshape(-1, 2)).reshape(len(u), 9, 10)
    return a[:, np.add.outer(np.arange(5), np.arange(5))]


def visual(net, random, rgb: np.ndarray, arr: dict) -> torch.Tensor:
    """Use torchvision preprocessing and layer hooks instead of hidden-state tuple positions."""
    import stable_pretraining as spt
    from torchvision.transforms import v2
    n = len(rgb)
    x = torch.zeros(128, 3, 224, 224, dtype=torch.uint8)
    x[:n*10] = torch.from_numpy(rgb).flatten(0, 1).permute(0, 3, 1, 2)
    x = v2.Compose([v2.ToDtype(torch.float32, scale=True),
                    v2.Normalize(**spt.data.dataset_stats.ImageNet), v2.Resize(224)])(x).cuda()
    pieces = []
    handles = [layer.register_forward_pre_hook(lambda module, args: pieces.append(args[0]))
               for layer in (net.encoder.encoder.layer[0], net.encoder.encoder.layer[6])]
    try:
        z = net.encoder(x, interpolate_pos_encoding=True).last_hidden_state
    finally:
        for hook in handles:
            hook.remove()
    all_z = net.projector(z[:, 0])[:10*n].reshape(n, 10, -1)
    check(np.array_equal(arr["z"], all_z.cpu().numpy()), "Wrong public global embedding")
    for k, v in zip(("early", "middle", "late"), [*pieces, z], strict=True):
        patches = v[:10*n:5, 1:].reshape(n, 2, 256, 192)
        check(np.array_equal(patches.half().cpu().numpy(), arr[k]), "Wrong ViT layer "+k)
    r = random(x[:10*n:5].contiguous(), interpolate_pos_encoding=True).last_hidden_state
    check(np.array_equal(r[:, 1:].reshape(n, 2, 256, 192).half().cpu().numpy(), arr["random"]),
          "Invalid random network")
    return all_z


def rollout(net, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Exact upstream rollout with a single observed token and no later real frame."""
    n = len(z)
    state = z[:, :5].reshape(n*5, 1, 1, 192)
    info = dict(pixels=state.new_zeros(n*5, 1, 1, 1), emb=state)
    y = net.rollout(info, u.reshape(n*5, 1, 5, 10))["predicted_emb"][:, 0, 1:]
    return y.reshape(n, 5, 5, 192)


@torch.inference_mode()
def main() -> None:
    from sklearn.preprocessing import StandardScaler
    from stable_worldmodel.wm.utils import load_pretrained
    args = run.video.options()
    gpu = run.lewm.visual.setup()
    root, cache = run.paths(args.pilot)
    source = signed(root/"submitted.json")
    spec = read(root/"design.json")
    check(source["design"] == sha(root/"design.json"), "Unmatched inputs")
    net = load_pretrained(str(run.lewm.WEIGHTS/"weights.pt")).eval().requires_grad_(False).cuda()
    torch.manual_seed(192041)
    random = type(net.encoder)(deepcopy(net.encoder.config)).eval().requires_grad_(False).cuda()
    check([run.archive.hashes(m) for m in (net, random)] == source["models"], "Different model weights")
    with h5py.File(run.base.DATA, "r", swmr=True) as f:
        check(run.design(f, args.pilot, gpu) == spec, "Changed experiment")
        groups = layout(spec, signed(run.manifest.OUT/"submitted.json"), f["ep_len"][:].astype(np.int64))
        palette = colors(*inputs(f, np.asarray(spec["controls"])))
        check(np.array_equal(palette, source["colors"]), "Wrong color or object selection")
        scaler = StandardScaler()
        scaler.mean_, scaler.scale_ = np.asarray(spec["scale"])
        scaler.n_features_in_ = 2
        checks = {}
        for part in ("fit", "calibration", "diagnostic"):
            rows = np.asarray(spec["layout"][part])
            for ix, j in enumerate(range(0, len(rows), 12)):
                key = f"{part}-{ix:03d}"
                record = root/"receipts"/(key+".json")
                check(source["chunks"][key] == sha(record), "Changed input chunk")
                receipt = signed(record)
                check(receipt["design"] == source["design"] and receipt["key"] == key, "Stale row selection")
                file = root/"checks"/(key+".json")
                ready = file.with_suffix(".verified.json") if args.verify else file
                if not (args.resume and ready.exists()):
                    arr = run.archive.retrieve(cache/(key+".npz"), receipt["arrays"])
                    check(set(arr) == {"physical", "actions", "measured", "binary", "early", "middle", "late",
                                       "random", "z", "prediction"}, "Unexpected field")
                    rgb, u = inputs(f, rows[j:j+12])
                    acts = windows(u, scaler)
                    check(digest(rgb) == receipt["rgb"] and np.array_equal(u, arr["physical"])
                          and np.array_equal(acts, arr["actions"]), "Wrong clip, action timing or units")
                    values, masks = labels(rgb, palette)
                    error = float(np.abs(values-arr["measured"]).max())
                    check(error < 1.e-10 and np.array_equal(masks, np.unpackbits(arr["binary"], axis=-1)),
                          "Wrong spatial labels")
                    z = visual(net, random, rgb, arr)
                    control = torch.as_tensor(acts, device=z.device)
                    pred = rollout(net, z, control)
                    check(np.array_equal(pred.cpu().numpy(), arr["prediction"]), "Wrong public rollout")
                    alternate = control.clone()
                    alternate[:, :, -1] += 1.
                    changed = rollout(net, z, alternate)
                    check(torch.equal(pred[:, :, :-1], changed[:, :, :-1])
                          and (pred[:, :, -1] != changed[:, :, -1]).any(-1).all().item(),
                          "Unresponsive or noncausal rollout")
                    run.seal(file, dict(receipt=sha(record), error=error, n=len(u)), args.verify)
                entry = signed(file) if args.verify else read(file)
                check(entry["receipt"] == sha(record) and entry["n"] == len(rows[j:j+12]), "Stale audit")
                checks[key] = entry
                if args.pilot or len(checks) % 20 == 0:
                    print("Rebuilt scene clips", key, flush=True)
    check(set(source["chunks"]) == set(checks), "Missing clips")
    run.seal(root/"audit.json", dict(submitted=sha(root/"submitted.json"), groups=groups, checks=checks,
                                     max_error=max(item["error"] for item in checks.values())), args.verify)
    print("Verified PushT scenes", groups, flush=True)


if __name__ == "__main__":
    main()
