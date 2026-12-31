"""Submit forecasts and plans from a restricted first image and five historical actions."""
from __future__ import annotations

import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_command_seed as checked
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_command_seed as train

prior, sha, fit = train.previous, train.sha, train.fit
history = prior.old
EXTRA = {"remove":"empty", "tail":"recent", "swap":"early", "swap_late":"late",
         "reset":None, "off":None}
ARMS = ("frozen", *train.seed.METHODS, *EXTRA)
METHODS = ("frozen", *train.seed.METHODS[:-1])


def folders(pilot: int) -> tuple:
    return tuple(p/"forecasts" for p in train.paths(pilot))


def approved(gpu: str, pilot: int) -> dict:
    root, _ = train.paths(pilot)
    book = train.rgb.verified(root/"training.json")
    receipt = train.rgb.verified(root/"checks.json")
    plan = train.design(gpu, pilot)
    check(plan == read(root/"design.json") and book["design"] == sha(root/"design.json") and
          receipt["source"] == sha(root/"training.json") and
          set(receipt["weights"]) == set(map(str, plan["weights"])) == set(book["weights"]) and
          all(set(x) == set(train.seed.METHODS) for x in receipt["weights"].values()),
          "Command history fitting incomplete")
    return book


def design(gpu: str, pilot: int) -> dict:
    root, _ = train.paths(pilot)
    files = (Path(__file__), Path(checked.__file__), ROOT/"analysis/mqr_jepa_command_forecasts.py",
             ROOT/"test_mqr_jepa_command_forecasts.py", ROOT/"analysis/mqr_jepa_predictor_content.py",
             ROOT/"analysis/mqr_jepa_motion_content.py", root/"training.json", root/"checks.json", prior.OUT)
    return dict(training=sha(root/"design.json"), code={str(p.relative_to(ROOT)):sha(p) for p in files},
                pilot=pilot, gpu=gpu, arms=list(ARMS), controls=EXTRA, primary="ring",
                micro=fit.MICRO, weights=train.design(gpu, pilot)["weights"], seed=612037)


def networks(w: int, pilot: int, book: dict) -> dict:
    root, cache = train.paths(pilot)
    frozen = train.old.pm.MotionMemory("frozen").to(fit.DEVICE).eval()
    return {"frozen":frozen, **{k:train.restore(root, cache, w, k, book)[0] for k in train.seed.METHODS}}


def reader(name: str) -> str:
    check(name in ARMS, "Unknown command arm")
    return "ring" if name in EXTRA else name


def policy(name: str) -> str:
    return name if name in ("off", "reset") else "keep"


def bound(net, name: str, previous: torch.Tensor):
    if name == "frozen":
        check(net.kind == "frozen", "Inactive reference required")
        return net
    check(net.mode == reader(name), "Wrong prior conditioning")
    return net.for_history(previous, EXTRA.get(name))


@torch.inference_mode()
def emit(model, net, name: str, batch: dict, stats: dict) -> dict:
    parts = []
    for i in range(0, len(batch["command"]), fit.MICRO):
        group = {k:v[i:i+fit.MICRO] for k,v in batch.items()}
        previous = group["previous"][:, 0].to(fit.DEVICE).contiguous()
        view = bound(net, name, previous)
        spec = history.Variant(name, intervention=policy(name), projector=False)
        parts.append(history.submit(model, view, spec, group, stats))
    return {k:np.concatenate([row[k] for row in parts]) for k in parts[0]}


def consistent(submitted: dict, n: int) -> None:
    check(set(submitted) == set(ARMS), "Missing a registered comparison")
    reference = submitted["frozen"]
    expected = dict(roll=(n, 7, 192), projected=(n, 8, 192), plan=(n, 5, 192),
                    issued=(n, 5, 10), actor=(n, 4, 10), response=(n, 4, 10))
    for name, panel in submitted.items():
        check(panel.keys() == expected.keys() and
              all(panel[k].shape == s and panel[k].dtype == np.float32 and np.isfinite(panel[k]).all()
                  for k,s in expected.items()), "Invalid response panel")
        check(all(np.array_equal(reference[k], panel[k]) for k in ("projected", "response")) and
              np.array_equal(reference["issued"][:, 0], panel["issued"][:, 0]),
              "Changed actor input or label")
        if name == "off":
            check(all(np.array_equal(reference[k], panel[k]) for k in expected), "Off did not recover Direct")
    check(np.array_equal(submitted["remove"]["roll"][:, 0], submitted["reset"]["roll"][:, 0]) and
          np.array_equal(submitted["remove"]["issued"][:, :2], submitted["reset"]["issued"][:, :2]),
          "Reset should equal an unprimed first transition")


def run(args) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    book = approved(gpu, args.pilot)
    root, cache = folders(args.pilot)
    plan = design(gpu, args.pilot)
    train.old.clips.save(root/"design.json", plan, args.verify)
    inputs, raw, sources = history.training()
    previous = read(prior.OUT)
    check(previous["design"] == prior.design() and previous["origins"] == sources["windows"][4480:],
          "Cannot align with earlier frozen forecasts")
    receipt = dict(design=sha(root/"design.json"), weights={}, inputs={})
    with sdpa_kernel_context("math"):
        for w in plan["weights"]:
            panel = inputs["weights"][str(w)]
            model = fit.checkpoint(w, panel)
            nets = networks(w, args.pilot, book)
            frozen = [fit.hashes(x) for x in (model, *nets.values())]
            batch = fit.features(w, "fit" if args.pilot else "evaluation", panel, raw, bool(args.pilot))
            if args.pilot:
                batch = {k:v[:train.B] for k,v in batch.items()}
            items = receipt["weights"][str(w)] = {}
            receipt["inputs"][str(w)] = {k:digest(v.numpy()) for k,v in batch.items()}
            submitted = {}
            for name in ARMS:
                record = emit(model, nets[reader(name)], name, batch, sources["normalization"])
                submitted[name] = record
                items[name] = fit.retain(cache/f"{w}-{name}.npz", record, args.verify)
                if not args.pilot and name in ("frozen", "empty"):
                    label = "plain_ring" if name == "empty" else name
                    check(items[name] == previous["weights"][str(w)][label], "Prior predictions changed")
                print("Submitted primed forecasts", w, name, flush=True)
            consistent(submitted, len(batch["command"]))
            check(frozen == [fit.hashes(x) for x in (model, *nets.values())], "Unexpected test-time learning")
            del submitted, batch, nets, model
            gc.collect()
            torch.cuda.empty_cache()
    check(design(gpu, args.pilot) == plan and book == approved(gpu, args.pilot), "Changed sources")
    train.rgb.seal(root/"receipts.json", receipt, args.verify)
    print("Verified prior-conditioned forecasts", len(receipt["weights"]), flush=True)


if __name__ == "__main__":
    run(train.options())
