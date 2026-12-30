"""Apply the split precision audit to every submitted window, including short tails."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_projection_precision as precision
from analysis import mqr_jepa_rgb_bn_control as control
from analysis.mqr_jepa_intact_audit import check, read

ref, sha = precision.original, precision.sha
study, old = ref.study, ref.old
absolute = "cad6ec1cb81f332df75184a73a9b8d5177ecc6e6341259239feb24d2efd80838"


def provenance() -> dict:
    folder = study.OUT
    record = folder / "scores.json"
    proof = folder / "precision.json"
    spec = precision.provenance()
    check(sha(record) == absolute and spec == read(proof) and
          read(proof.with_suffix(".verified.json")) == dict(record=absolute, precision=sha(proof))
          and read(record.with_suffix(".verified.json")) == dict(record=absolute), "Changed scoring record")
    files = [Path(__file__), ROOT/"test_mqr_jepa_projection_all.py",
             ROOT/"analysis/mqr_jepa_projection_all_protocol.md"]
    return dict(scores=absolute, check=sha(proof), code={str(p.relative_to(ROOT)):sha(p) for p in files})


def merge(segments: list[dict], expected: int) -> dict:
    """Reject a repeat of the first micro-batch in lieu of an incomplete tail."""
    check(len(segments) == (expected+old.MICRO-1)//old.MICRO and expected > 0, "Missing chunks")
    for i, data in enumerate(segments):
        count = min(old.MICRO, expected-i*old.MICRO)*7*192
        check(data["total"] == count and 0 <= data["exceeded"] <= count, "Bad chunk length")
    return {k:(sum if k in ("exceeded","total") else max)(row[k] for row in segments)
            for k in segments[0]}


def replay(model, net, row: dict, commands: dict, previous: dict) -> dict:
    """No use of physical labels. Reconstruct Z from CLS, then audit on the submitted prefixes."""
    device = study.fit.DEVICE
    for part, length in zip(old.PARTS, (384,372), strict=True):
        h = row[part+"_h"]
        check(h.shape == (length,8,192), "Incomplete CLS submission")
        for i in range(0, length, old.MICRO):
            x = torch.as_tensor(h[i:i+old.MICRO], device=device)
            p = model.projector(x.reshape(-1,192)).reshape_as(x)
            ref.identity(row[part+"_z"][i:i+old.MICRO], p)
    state, results = study.storage.state(net), {}
    starts = row["evaluation_z"][:, 0]
    for arm in (*old.ARMS, *(old.MEMORY if "swap" in row else ())):
        method = arm if arm in old.MEMORY else "keep"
        actions = commands.get(arm, commands["keep"])
        pieces = []
        for j in range(0, len(starts), old.MICRO):
            def part(a):
                return torch.as_tensor(np.ascontiguousarray(a[j:j+old.MICRO]), device=device)
            pieces.append(precision.correction(model, part(starts), part(actions), part(row[arm]),
                                               state, net.kind, method))
        check(pieces[0] == previous[arm], "First chunk differs from prior replay")
        results[arm] = merge(pieces, len(starts))
    check(results.keys() == previous.keys(), "Unverified conditions")
    return results


@torch.inference_mode()
def content(verify: bool) -> None:
    design = provenance()
    gpu = study.fit.bind()
    from sdpa_policy import sdpa_kernel_context

    plan, raw = old.registered(gpu)
    calibration = ref.run.approved(gpu)
    prior = old.verified(old.OUT / "receipts.json")
    manifest = ref.check_grid(gpu, prior)
    book = old.trained(gpu)
    before = old.verified(study.OUT / "scores.json")["checks"]
    commands = old.commands(old.inputs.raw_part(raw, "evaluation")["command"], plan["normalization"])
    groups = {}
    with sdpa_kernel_context("math"):
        for w, name in ref.run.selected(False):
            key = str(w)
            model, net, _ = study.fit.restore(w, name, ref.run.N, book, study.fit.DEVICE)
            hashes = [study.storage.hashes(m) for m in (model, net)]
            values = ref.run.moments(w, name, calibration["models"][key][name])
            group = groups.setdefault(key, {})[name] = {}
            for mode, sig in manifest["models"][key][name].items():
                row = study.storage.retrieve(study.path(w, name, mode), sig)
                with ref.buffers(model, values, mode):
                    group[mode] = replay(model, net, row, commands, before[key][name][mode])
                print("Checked full projections", w, name, mode, flush=True)
            check(hashes == [study.storage.hashes(m) for m in (model, net)], "State change")
            del row, net, model
            gc.collect()
            torch.cuda.empty_cache()
    total = [z for weight in groups.values() for method in weight.values()
             for mode in method.values() for z in mode.values()]
    check(len(total) == 420 and sum(x["total"] for x in total) == 420*372*7*192
          and design == provenance() and book == old.trained(gpu) and calibration == ref.run.approved(gpu),
          "Changed inputs or incomplete full audit")
    old.seal(study.OUT / "full_precision.json", dict(design=design, checks=groups), verify)
    print("Verified all projection windows", len(total), flush=True)


def controls(args) -> None:
    """Retain the original simulation and only replace its independent precision check."""
    source = control.motion.forecast.checked
    check(source is precision.audit, "Unexpected verification path")
    _, out = control.run.folders(args.pilot)
    design = dict(provenance(), original=sha(out / "design.json"), controls=sha(out / "receipts.json"))
    if not args.pilot:
        study.fit.clips.save(out / "precision.json", design, args.verify)
    with patch.object(source, "correction", precision.correction):
        control.audit(args)
    check(design == dict(provenance(), original=sha(out / "design.json"), controls=sha(out / "receipts.json")),
          "Different verified controls")
    if args.verify:
        outcomes = old.verified(out / "outcomes.json")
        rows = [r for group in outcomes["checks"].values() for cells in group.values() for r in cells]
        check(rows and all(v["total"] > 0 and v["correction"] <= precision.LIMIT for v in rows),
              "Incomplete control decomposition")
        study.fit.clips.save(out / "precision.verified.json", dict(precision=sha(out / "precision.json"),
                             record=sha(out / "outcomes.json"), calls=len(rows)), False)
    print("Verified split precision control", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--pilot", action="store_true")
    flags.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    check(1 <= options.workers <= 12 and (not options.pilot or options.control), "Wrong audit options")
    if options.control:
        controls(options)
    else:
        content(options.verify)
