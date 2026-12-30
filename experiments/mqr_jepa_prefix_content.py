"""Freeze UR5 prefix interventions at a constant number of memory updates."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_predictor_real as score
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from mqr.jepa import prefix_content as content

base, fit, e1 = score.run, score.fit, score.e1
history, save = base.history, base.signed.frames.save
CACHE = base.CACHE/"equal"
OUT = base.BASE/"equal"
GROUPS = ("validation", "test")
PROTOCOL = ROOT/"analysis/mqr_jepa_prefix_content_protocol.md"
METHODS = content.CONDITIONS


def design(gpu: str) -> dict:
    files = (Path(__file__), PROTOCOL, Path(content.__file__), Path(score.__file__), score.OUT,
             ROOT/"analysis/mqr_jepa_prefix_content.py", ROOT/"analysis/mqr_jepa_predictor_real_channels.py",
             base.OUT, ROOT/"test_mqr_jepa_prefix_content.py")
    return dict(gpu=gpu, methods=list(METHODS), primary="support", donor_stride=149,
                source=base.versions(), code={str(p.relative_to(ROOT)): e1.sha256_file(p) for p in files})


def support_indices(offset: int, n: int) -> np.ndarray:
    """Assign unique support windows across the consecutive held splits."""
    check(0 <= offset and n > 0 and offset+n <= 351, "Unexpected held panel")
    return (149*np.arange(offset, offset+n)+19) % 558


def nearest(visible: np.ndarray, past: np.ndarray) -> np.ndarray:
    """Only compare matching, observed step-15 frames, never a continuation."""
    check(visible.ndim == past.ndim == 2 and visible.shape[1] == past.shape[1]
          and len(past) > 0 and np.isfinite(visible).all() and np.isfinite(past).all(),
          "Invalid boundary images")
    u, v = visible.astype(float), past.astype(float)
    dist = (u*u).sum(1)[:, None]+(v*v).sum(1)[None]-2.*(u@v.T)
    return np.argmin(dist, axis=1)


def make_sources(d: dict, support: dict, offset: int) -> dict:
    """Expose only the permitted history to each branch."""
    n = len(d["starts"])
    fixed = support_indices(offset, n)
    matched = nearest(d["z"][:, 3], support["z"][:, 3])
    permuted = base.negative_indices(d["starts"])
    check(len(support["starts"]) == 558 and (support["starts"][:, 0] < 80).all()
          and (d["starts"][:, 0] >= 80).all(), "Non-causal support set")
    x, a = support["z"][:, :3], support["actions"][:, :3]
    def avg(values: np.ndarray) -> np.ndarray:
        m = values.astype(float).mean(0).astype(values.dtype)
        return np.broadcast_to(m, (n, *m.shape))

    return dict(support=(x[fixed], a[fixed]), nearest=(x[matched], a[matched]),
                other=(d["z"][permuted, :3], d["actions"][permuted, :3]),
                mean=(avg(x), avg(a)),
                positions=np.stack([fixed, matched, permuted], 1))


def visible(z: np.ndarray, u: np.ndarray, alternates: dict) -> dict:
    """No storage for continuation frames, goals or commands."""
    own = base.prefix(z, u)
    early = {k: content.Early(*(torch.from_numpy(x.copy()).to(fit.DEVICE) for x in v))
             for k, v in alternates.items()}
    items = {m: content.replace_early(own, early.get(m, early["support"]), m) for m in METHODS}
    check(all(torch.equal(p.z[:, 3:], own.z[:, 3:])
              and torch.equal(p.actions[:, 3:], own.actions[:, 3:]) for p in items.values()),
          "Changed a visible recent input")
    return items


def batches(d: dict, idx: np.ndarray, sources: dict):
    for i in range(0, len(idx), base.real.BATCH):
        j = idx[i:i+base.real.BATCH]
        early = {k: (v[0][j], v[1][j]) for k, v in sources.items() if k != "positions"}
        yield j, visible(d["z"][j, :6], d["actions"][j, :5], early)


def propose(model, nets: dict, d: dict, support: dict, offset: int, original: dict) -> dict:
    """Separate command proposal and forecast; preserve the previous batch layout exactly."""
    net = nets[base.PRIMARY]
    check(model.predictor.pos_embedding.size(1) == 3, "Intervention intersects the AR context")
    src = make_sources(d, support, offset)
    rule = history.HistoryPolicy()
    result = {"positions": src["positions"], "ids": d["starts"]}
    for key, mask in base.regimes(d).items():
        rows = {m: [] for m in METHODS}
        for j, variants in batches(d, np.flatnonzero(mask), src):
            goal = torch.from_numpy(d["z"][j, 10].copy()).to(fit.DEVICE)
            for m, p in variants.items():
                rows[m].append(history.plan(model, net, p, goal, rule).actions.cpu().numpy())
        reference = original[key+"__"+base.PRIMARY]
        for m, parts in rows.items():
            y = np.concatenate(parts)
            check(np.array_equal(y[:, 0], reference[:, 0])
                  and (m != "own" or np.array_equal(y, reference)), "Changed initial or baseline action")
            result[key+"__"+m] = y

    fields = {key+"_"+m: [] for m in METHODS for key in ("forecast", "state", "z", "action")}
    for j, variants in batches(d, np.arange(len(d["starts"])), src):
        future = torch.from_numpy(d["actions"][j, 5:].copy()).to(fit.DEVICE)
        recent = history.HistoryPolicy(writes=2)
        ref = history.initialize(net, variants["own"], recent, 2)
        for m, p in variants.items():
            h = content.trace(net, p)
            check(torch.equal(h[:, 1], history.initialize(net, p, rule, 2).h)
                  and torch.equal(history.initialize(net, p, recent, 2).h, ref.h),
                  "Different recent history")
            pred = history.forecast(model, net, p, future, rule)
            frozen = history.forecast(model, nets["frozen"], p, future, rule)
            check(np.array_equal(frozen.cpu().numpy(), original["frozen"][j]),
                  "Altered frozen forecast")
            for k, v in (("forecast", pred), ("state", h), ("z", p.z), ("action", p.actions)):
                fields[k+"_"+m].append(v.cpu().numpy())
    result.update({k: np.concatenate(v) for k, v in fields.items()})
    check(np.array_equal(result["forecast_own"], original[base.PRIMARY])
          and all(np.isfinite(a).all() for a in result.values()), "Altered original rollout")
    return result


@torch.inference_mode()
def run(verify: bool, pilot: bool) -> None:
    gpu = e1.bind_gpu()
    from sdpa_policy import sdpa_kernel_context

    inputs, receipts = score.inventory()
    trained, _, _ = base.simulated.training()
    spec = design(gpu)
    if not pilot:
        save(OUT/"design.json", spec, verify)
    panels = {}
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            model = fit.checkpoint(w, trained["weights"][str(w)])
            nets = base.simulated.networks(w)
            before = [fit.hashes(m) for m in (model, *nets.values())]
            for view in base.VIEWS:
                label = f"{view}-s{w}"
                parts = base.load(gpu, view, w, inputs)
                offset = 0
                panels[label] = {}
                for key in GROUPS:
                    file = f"{key}-{label}.npz"
                    old = fit.retrieve(base.CACHE/file, receipts[label][key]["arrays"])
                    rows = propose(model, nets, parts[key], parts["support"], offset, old)
                    check(before == [fit.hashes(m) for m in (model, *nets.values())], "Model drift")
                    if pilot:
                        print("Checked prefix pilot", label, key, flush=True)
                        return
                    panels[label][key] = fit.retain(CACHE/file, rows, verify)
                    offset += len(parts[key]["starts"])
                    print("Checked prefix submissions", label, key, flush=True)
                check(offset == 351, "Incomplete assignment")
            del nets, model
            gc.collect()
            torch.cuda.empty_cache()
    check(spec == design(gpu) and set(panels) == set(receipts), "Incomplete evaluation")
    save(OUT/"submitted.json", dict(design=e1.sha256_file(OUT/"design.json"), panels=panels), verify)
    print("Verified prefix submissions", len(panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arg = parser.add_mutually_exclusive_group()
    arg.add_argument("--verify", action="store_true")
    arg.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.verify, args.pilot)
