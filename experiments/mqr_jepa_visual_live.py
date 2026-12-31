"""Run the compact, command-conditioned visual observer in an upstream Reacher World."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_visual_control as prior
from mqr.jepa import visual_live as runtime

live, archive, seal = prior.live, prior.archive, prior.seal
native = prior.native
SEEDS = (931621, 931717, 931829)


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--panel", choices=("known", "extra"), default="known")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    check(args.pilot >= 0, "Positive pilot index required")
    return args


def paths(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.pilot:
        root = native.CACHE/"visual_live"/args.panel/f"trial{args.pilot}"
        return root, root/"arrays"
    return native.OUT/"visual_live"/args.panel, native.CACHE/"visual_live"/args.panel


def extension(pool: np.ndarray, occupied: set[int]) -> dict:
    """Use the next 50 already enumerated origins after the earlier 500 and three pilots."""
    if (pool.shape != (557,) or pool.dtype.kind not in "iu" or not np.array_equal(np.unique(pool), pool)
            or pool.min() < 0 or pool.max() >= 10000):
        raise ValueError("Need 557 sorted distinct origins")
    rng = np.random.default_rng(live.study.SERIES)
    episodes = rng.permutation(pool)
    starts = rng.integers(0, 176, len(episodes))
    if not set(episodes[:503]).issubset(occupied) or set(episodes[503:]).intersection(occupied):
        raise ValueError("Different previous sources or reused video")
    rows = np.c_[episodes*201+starts, episodes, starts][503:553]
    selected = rows[np.argsort(rows[:, 0])].tolist()
    return {f"r{j}": dict(seed=seed, selection=selected) for j, seed in enumerate(SEEDS)}


def groups(pilot: int, panel: str) -> dict:
    if pilot or panel == "known":
        return prior.groups(pilot)
    if panel != "extra":
        raise ValueError("Unknown panel")
    data, _ = prior.training.data.paths(0)
    source = read(data/"design.json")
    occupied = {e for rows in source["layout"].values() for e, _ in rows}
    check(len(occupied) == 3050 and signed(data/"submitted.json")["design"] == sha(data/"design.json")
          and signed(data/"audit.json")["submitted"] == sha(data/"submitted.json"), "Training source inventory")
    for trial in (0, 1):
        for group in prior.groups(trial).values():
            occupied.update(e for _, e, _ in group["selection"])
    pool = live.study.permitted()
    occupied.update(e for g in live.study.allocation(pool, 1) for _, e, _ in g["selection"])
    check(len(occupied) == 3656, "Unexpected reference groups")
    return extension(pool, occupied)


def design(args: argparse.Namespace) -> tuple:
    upstream, cfg, data, scaler, spec = live.inputs(int(bool(args.pilot)))
    bank, origin = prior.weights(int(bool(args.pilot)))
    model = runtime.VisualResponse(bank["ring"])
    # Do not open any previously executed control trace or score table during live deployment.
    folder, _ = prior.paths(int(bool(args.pilot)))
    check(read(folder/"audit.verified.json") == dict(record=sha(folder/"audit.json"))
          and read(folder/"design.json") == prior.design(int(bool(args.pilot)), spec["common"]["gpu"], origin),
          "Unverified parent controller")
    files = (Path(__file__), Path(runtime.__file__), Path(live.__file__), Path(live.live.__file__),
             Path(prior.__file__), Path(prior.vp.__file__), ROOT/"analysis/mqr_jepa_visual_live.py",
             ROOT/"analysis/mqr_jepa_visual_live_protocol.md", ROOT/"test_mqr_jepa_visual_live.py")
    arms = ["original", "ring"] if args.panel == "extra" or args.pilot else ["ring"]
    details = dict(pilot=args.pilot, panel=args.panel, groups=groups(args.pilot, args.panel), common=spec["common"],
                   fit=origin, control=sha(folder/"audit.json"), arms=arms, state=archive.hashes(model),
                   parameters=sum(p.numel() for p in model.parameters()), weight_bytes=model.nbytes,
                   files={str(k.relative_to(ROOT)): sha(k) for k in files})
    return upstream, cfg, data, scaler, details, model


def capture(actor: runtime.LearnedMomentumPolicy, execute) -> tuple:
    take = actor.recorder.take
    steps = []
    sizes = []
    get = actor.get_action

    def collect(n):
        r = take(n)
        steps.append(tuple(v.detach().cpu().numpy().copy() for v in r))
        return r

    def sample(*args, **kwargs):
        x = get(*args, **kwargs)
        sizes.append(actor.state_bytes)
        return x

    with patch.object(actor.recorder, "take", collect), patch.object(actor, "get_action", sample):
        result = execute()
    n = sum(int(m.sum()) for m in result["alive"][::25])
    check(actor.recorder.calls == 30*n and len(steps) == len(result["alive"][::25]), "Unexpected solving budget")
    out = {k: result[k] for k in ("alive", "sent", "hit", "success")}
    for j, (p, u) in enumerate(steps):
        out[f"path_{j}"], out[f"mean_{j}"] = p, u
    return dict(**out, impulse=actor.equivalent, history=actor.history), max(sizes)


@torch.inference_mode()
def main() -> None:
    args = options()
    upstream, template, dataset, scale, cfg, observer = design(args)
    root, cache = paths(args)
    seal(root/"design.json", cfg, False)
    identity = sha(root/"design.json")
    model = upstream.swm.wm.utils.load_pretrained(template.policy).eval().requires_grad_(False).cuda()
    model.interpolate_pos_encoding = True
    observer.cuda()
    receipts = {}
    for key, g in cfg["groups"].items():
        for arm in cfg["arms"][::-1 if args.verify else 1]:
            label = key+"-"+arm
            path = root/"runs"/(label+".json")
            ready = path.with_suffix(".verified.json") if args.verify else path
            if not (args.resume and ready.exists()):
                local, spec = live.study.local(template, g)
                actor = runtime.LearnedMomentumPolicy.create(model, scale, upstream.img_transform(local),
                              observer if arm == "ring" else None, seed=g["seed"])
                with native.native.renderer() as gl:
                    torch.cuda.synchronize()
                    begin = perf_counter()
                    raw, size = capture(actor, lambda: native.base.replay_world(upstream, local, dataset, spec, actor))
                    torch.cuda.synchronize()
                    elapsed = perf_counter()-begin
                meta = archive.retain(cache/(label+".npz"), raw, args.verify)
                seal(path, dict(design=identity, label=label, arrays=meta, state_bytes=size,
                                rounds=actor.recorder.calls, gl=gl), args.verify)
                print("Submitted visual Reacher", label, "seconds", round(elapsed, 4), flush=True)
            r = signed(path) if args.verify else read(path)
            check(r["label"] == label and r["design"] == identity, "Wrong live method")
            receipts[label] = sha(path)
    check(archive.hashes(observer) == cfg["state"], "Changed response network")
    seal(root/"submitted.json", dict(design=identity, runs=receipts), args.verify)


if __name__ == "__main__":
    main()
