"""Audit the two original GPU input layouts without changing either UR5 submission."""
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
from analysis import mqr_jepa_ur5_execution as ref
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_real_pusht as archive

run, fit, sha, source = ref.run, ref.fit, ref.sha, ref.source
SUBMITTED = "6b4408da1ae3e47622ff07e8a1dd44257b79aa2e73ac67f0cd9a10d64ad4e276"
FAILURE = "38d04e361915db55f5029798b405d307d52deb877e66410ce75b7f32e4646b7c"
LIMIT = 1.e-8


def provenance(root: Path) -> dict:
    paths = [Path(__file__), ROOT / "analysis/mqr_jepa_execution_precision_protocol.md",
             ROOT / "test_mqr_jepa_execution_precision.py", Path(archive.__file__)]
    log = ROOT / ".external/jepa-study/log/ur5_execution-double-1.log"
    check(sha(root / "submitted.json") == SUBMITTED and sha(log) == FAILURE
          and "ValueError: Previous readout discrepancy" in log.read_text(),
          "Missing original failure or different submission")
    return dict(log=FAILURE, submitted=SUBMITTED, readout_limit=LIMIT,
                code={str(p.relative_to(ROOT)): sha(p) for p in paths})


def layout(ids: np.ndarray, legacy: bool) -> list[slice]:
    """Return the original split batches or the live four-episode batches, without padding."""
    check(ids.ndim == 1 and np.issubdtype(ids.dtype, np.integer)
          and np.array_equal(np.unique(ids), np.arange(136)) and (np.diff(ids) >= 0).all(),
          "Incomplete or unsorted time stream")
    edges = [0, 80, 104, 136] if legacy else [0, *range(80, 137, 4)]
    ends = np.searchsorted(ids, edges)
    return [slice(i, min(i + 32, hi)) for lo, hi in zip(ends[:-1], ends[1:])
            for i in range(lo, hi, 32)]


def variation(a: np.ndarray, b: np.ndarray) -> dict:
    """Maximum absolute change and number of affected windows and coordinates."""
    high = ref.difference(a, b)
    delta = abs(a-b).reshape(len(a), -1)
    return dict(maximum=high, rows=int((delta.max(1) > 0.).sum()), changed=int((delta > 0.).sum()),
                above=int((delta > LIMIT).sum()), total=int(delta.size))


def require_same(a: np.ndarray, b: np.ndarray) -> None:
    check(a.shape == b.shape and a.dtype == b.dtype and np.isfinite(a).all()
          and digest(a) == digest(b), "Different native prediction, dtype, or input")


def replay_grid(model, data: dict, stats: np.ndarray, actions: np.ndarray, live: np.ndarray) -> dict:
    """Hold FP32 inputs fixed and cross the two batching plans with the two entry points."""
    ids, z, raw = data["starts"][:, 0], data["z"], data["raw"]
    check(z.shape == (909, 11, 192) and actions.shape == (909, 10, 10)
          and raw.shape == (909, 50, 2) and live.shape == (909, 5, 192)
          and live.dtype == np.float64 and np.isfinite(live).all(),
          "Incomplete inputs")
    scale = run.tensor(stats)
    normalized = ((run.tensor(raw)-scale[0])/scale[1]).float().reshape(actions.shape)
    require_same(normalized.cpu().numpy(), actions)
    saved = data["context"]
    plans, rows = {}, {}
    for scheme in ("archive", "stream"):
        parts = layout(ids, scheme == "archive")
        rows[scheme] = [int(sl.stop-sl.start) for sl in parts]
        old, new = [], []
        for sl in parts:
            past = torch.as_tensor(z[sl, :6], device=scale.device)
            command = torch.as_tensor(actions[sl], device=scale.device)
            old.append(archive.forecast(model, past, command)["context"].cpu().numpy())
            observed = run.tensor(z[sl, 3:6])
            previous, given = run.tensor(raw[sl, :25]), run.tensor(raw[sl, 25:])
            require_same(observed.float().cpu().numpy(), past[:, -3:].cpu().numpy())
            segment = torch.cat((previous[:, -10:], given), 1)
            blocks = ((segment-scale[0])/scale[1]).float().reshape(len(segment), 7, 10)
            require_same(blocks.cpu().numpy(), command[:, 3:].cpu().numpy())
            new.append(run.channel.imagine(model, observed, previous, given, scale).cpu().numpy())
        plans[scheme] = (np.concatenate(old), np.concatenate(new))
    a, b = plans["archive"]
    c, d = plans["stream"]
    require_same(a, saved)
    require_same(d, live)
    return dict(chunk_sizes=rows, source=digest(a), live=digest(d), actions=digest(actions),
                batches_archive=variation(a, c), batches_stream=variation(b, d),
                call_archive=variation(a, b), call_stream=variation(c, d),
                total=variation(a, d), support=variation(a[:558], d[:558]),
                subsequent=variation(a[558:], d[558:]))


def direct(data: dict, context: np.ndarray) -> dict:
    """Refit the UR5 kernel readout without execution correction at each cutoff."""
    z = data["z"].astype(float)
    ids = data["starts"][:, 0]
    check(context.shape == (len(z), 5, 192) and np.isfinite(context).all(),
          "Missing direct forecast inputs")
    output = {}
    for h in ref.TIMES:
        parts = ref.forward_input(z[:, 5], data["raw"][:, 25:], context.astype(float), h, True)
        y = z[:, 5+h//5] - z[:, 5]
        fit_rows = ids < 80
        fitter = ref.PrefixFit(tuple(x[fit_rows] for x in parts), y[fit_rows])
        estimates = []
        for step in range(80, 136, 4):
            select = (ids >= step) & (ids < step+4)
            check(len(fitter.x) == int((ids < step).sum()) and select.any(), "Bad fit cutoff")
            val = fitter.replay(tuple(x[select] for x in parts), y[select], {})
            estimates.append(z[select, 5] + val["live"])
        output[f"f{h}_direct"] = np.concatenate(estimates)
    return output


def decompose(old: np.ndarray, live: np.ndarray, rebuilt_old: np.ndarray, rebuilt_live: np.ndarray) -> dict:
    """Disallow a common offset as well as unexplained differences in the two outputs."""
    a, b = ref.difference(old, rebuilt_old), ref.difference(live, rebuilt_live)
    check(old.shape == live.shape, "Mismatched archives")
    unexplained = ref.difference(live-old, rebuilt_live-rebuilt_old)
    check(max(a, b, unexplained) <= LIMIT, "Unexplained readout error")
    return dict(old=a, live=b, residual=unexplained, original=variation(old, live))


def by_source(panels: dict, views: tuple, seeds: tuple) -> dict:
    """Keep the overall, camera and weight effects separate under either comparator."""
    check(set(panels) == {f"{v}-s{w}" for w in seeds for v in views}, "Incomplete source panel")
    return dict(overall=ref.summarize(list(panels.values())),
                cameras={v: ref.summarize([panels[f"{v}-s{w}"] for w in seeds]) for v in views},
                weights={str(w): ref.summarize([panels[f"{v}-s{w}"] for v in views]) for w in seeds})


def control(panel: str, values: dict, data: dict, model, stats: np.ndarray, actions: np.ndarray,
            cache: Path, record: dict, original, alternative: dict) -> dict:
    """Apply the prior baseline test to the exact old predictors and require matching live results."""
    package = fit.retrieve(cache/panel/"support.npz", record["support"])
    context = np.concatenate((package["direct"], values["raw_direct"]))
    grid = replay_grid(model, data, stats, actions, context)
    prior, current = direct(data, data["context"]), direct(data, context)
    prior["direct"] = values["direct"]
    gaps = original(panel, prior)
    result = {}
    previous = read(source.prior.OUT/"submitted.json")["cells"][panel]
    for key, proposed in current.items():
        task = key.split("_")[0]
        path = source.prior.CACHE / "native" / f"{panel}-{task}.npz"
        with np.load(path, allow_pickle=False) as f:
            old = f["none"]
        check(digest(old) == previous[task]["arrays"]["none"], "Wrong earlier prediction")
        result[task] = decompose(old, values[key], prior[key], proposed)
        alternative[key] = old
    alternative["raw_direct"] = data["context"][data["starts"][:, 0] >= 80]
    return dict(matched=gaps, components=result, grid=grid,
                original_passed=all(x["original"]["maximum"] <= LIMIT for x in result.values()))


@torch.inference_mode()
def audit(verify: bool) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    spec, inputs, root, cache = run.design(gpu, False)
    identity = provenance(root)
    book = run.receipt.verified(root/"submitted.json")
    check(spec == read(root/"design.json") and book["design"] == sha(root/"design.json")
          and set(book["panels"]) == set(inputs["panels"]), "Different input manifest")
    operators, weights = ref.models(inputs["heads"], False)
    _, _, seeds, views = source.parameters(False)
    raw, _ = source.prior.inventory(False)
    inventory = read(fit.tokens.OUT)["weights"]
    details, panels, alternate = {}, {}, {}
    original = ref.baseline
    with sdpa_kernel_context("math"):
        for w in seeds:
            model = fit.checkpoint(w, inventory[str(w)])
            before = fit.hashes(model)
            for v in views:
                label = f"{v}-s{w}"
                data, stats = source.inverse.load(gpu, raw, w, v)
                actions = np.concatenate([raw[s]["actions"] for s in archive.SPLITS])
                record = book["panels"][label]
                alternative = {}

                def matched(name, values):
                    check(name == label, "Wrong camera or model")
                    return control(name, values, data, model, stats, actions, cache, record,
                                   original, alternative)

                with patch.object(ref, "baseline", side_effect=matched) as inspect:
                    detail, out = ref.check_panel(model, data, stats, cache, root, label,
                                                  operators, weights, inputs, record, False)
                    inspect.assert_called_once()
                check(before == fit.hashes(model) and ref.baseline is original
                      and len(alternative) == 4, "Changed model or missing comparison")
                details[label] = detail
                panels[label] = ref.losses(data, out)
                alternate[label] = ref.losses(data, {**out, **alternative})
                print("Checked paired precision", label, flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(spec == run.design(gpu, False)[0] and identity == provenance(root)
          and book == run.receipt.verified(root/"submitted.json") and len(panels) == 6
          and not details["image-s0"]["prior"]["original_passed"], "Missing original failure or changed inputs")
    info = {str(i): {k: m.info for k, m in cells.items()} for i, cells in operators.items()}
    result = dict(submitted=SUBMITTED, protocol=identity, checks=details, inverses=info,
                  episodes=panels, **by_source(panels, views, seeds),
                  old_baseline_sensitivity=by_source(alternate, views, seeds))
    run.receipt.seal(root/"scores_precision.json", result, verify)
    print("Verified decomposed UR5 precision", len(panels), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    audit(parser.parse_args().verify)
