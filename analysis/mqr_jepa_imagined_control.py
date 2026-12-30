"""Replay actor-conditioned physics with the independent differentiable planning path."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from multiprocessing import get_context
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_predictor_control as playback
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_imagined_control as study

e1, fit, physical = study.e1, study.fit, study.physical
OUT = study.OUT/"outcomes.json"


class Planner:
    """The shared physical audit supplies no model inputs beyond start, goal and history."""

    def __init__(self, nets: dict, name: str, records: list, data: dict):
        self.nets, self.name = nets, name
        self.records, self.data = records, data
        self.calls = 0

    def plan(self, model, start, goal, previous, *, method):
        check(method == self.name and self.calls < len(self.records), "Unexpected solve")
        key = ("first_delta", "second_delta")[self.calls]
        trained, intervention = study.setting(method, self.calls)
        plan = self.nets[trained].plan(model, start, goal, previous, method=intervention)
        shift = plan.adjustment.cpu().numpy()
        check(digest(shift) == self.records[self.calls]["adjustment"] == digest(self.data[key]),
              "Different intervention at the same actor state")
        self.calls += 1
        return plan


def records(batch: dict, errors: dict, meta: dict, origins: list) -> list:
    rows = [dict(weight=meta["weight"], draw=meta["draw"], slot=i, source=s, start=t, arms={})
            for i,(s,t) in enumerate(origins)]
    for name, values in batch.items():
        first, peak, rms = playback.difference(values, batch["frozen"])
        index, effect, _ = playback.difference(values, batch[study.PRIMARY])
        prefix = values["first_delta"].reshape(-1,25,2)
        residual = physical.issue(prefix, values["second_delta"].reshape(-1,25,2),
                                  values["slots"], values["stops"])
        for i, row in enumerate(rows):
            t = int(values["stops"][i])
            row["arms"][name] = dict(stop=t, success=int(values["success"][i]), first=int(first[i]),
                                      peak=float(peak[i]), rms=float(rms[i]),
                                      issued=digest(values["sent"][i,:t]), first_to_primary=int(index[i]),
                                      peak_to_primary=float(effect[i]), final_error=errors[name][i].tolist(),
                                      residual_mse=float(np.square(residual[i,:t].astype(float)).mean()),
                                      residual_max=float(abs(residual[i,:t]).max()))
    return rows


def stage_effect(data: list, treatment: str, reference: str) -> dict:
    """Use the same ordered 600 sources in each of the three weights, including early stops."""
    ordered = sorted(data, key=lambda r: (r["weight"], r["draw"], r["slot"]))
    keys = [(r["source"], r["start"], r["draw"], r["slot"]) for r in ordered]
    check(len(keys) == 1800 and len(set(k[0] for k in keys)) == 600 and keys == keys[:600]*3
          and [r["weight"] for r in ordered] == np.repeat(sorted(TRAIN), 600).tolist(),
          "Unmatched stage pairs")
    y, z = ([r["arms"][name] for r in ordered] for name in (treatment, reference))
    d = np.array([a["success"]-b["success"] for a,b in zip(y,z, strict=True)]).reshape(3,-1)
    return dict(rescued=int((d == 1).sum()), harmed=int((d == -1).sum()),
                changed=sum(a["issued"] != b["issued"] for a,b in zip(y,z, strict=True)),
                contrast=playback.contrast(d))


def summarize(rows: list) -> dict:
    result = {ref: {name: playback.paired(rows, name, ref) for name in study.ARMS}
              for ref in ("frozen", study.PRIMARY)}
    for name in study.ARMS:
        arm = [r["arms"][name] for r in rows]
        res = result["frozen"][name]
        res.update(solver_examples=len(arm)+res["replan"],
                   residual_rms=float(np.sqrt(np.mean([a["residual_mse"] for a in arm]))),
                   residual_abs_max=max(a["residual_max"] for a in arm))
    result["extra"] = {a+"_minus_"+b: stage_effect(rows, a,b) for a,b in (
        (study.PRIMARY,study.FIRST), (study.PRIMARY,study.SECOND), ("policy_clone","policy_detached"),
        ("policy_no_time","policy_goal"), (study.FIRST,study.SECOND))}
    return result


def verify_cell(model, nets, processor, scaler, archive, pool, key: str, meta: dict, cell: dict) -> list:
    base = physical.baseline(key, meta)
    check(base["starts"] == cell["origins"] and np.array_equal(cell["scale"],
          np.stack([scaler.mean_, scaler.scale_])), "Changed starts or command statistics")
    data = playback.reconstruct(archive, cell["origins"])
    results, errors = {}, {}
    for name in study.ARMS:
        info = cell["arms"][name]
        check(read(study.OUT/key/(name+".json")) == info, "Changed receipt")
        arrays = fit.retrieve(study.CACHE/key/(name+".npz"), info["arrays"])
        rec = info["receipt"]
        if name == "frozen":
            physical.check_baseline(base, rec, arrays)
        study.check_pair(name, rec, arrays, results, cell["arms"])
        spec = SimpleNamespace(projector=False, intervention=name)
        adapter = Planner(nets, name, rec["calls"], arrays)
        errors[name] = playback.replay(model, adapter, spec, data, rec, arrays,
                                       processor, scaler, meta["draw"], pool)
        check(adapter.calls == len(rec["calls"]), "Skipped solve")
        results[name] = arrays
    return records(results, errors, meta, cell["origins"])


@torch.inference_mode()
def audit(verify: bool, workers: int) -> None:
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context

    check(1 <= workers <= 12, "Invalid workers")
    gpu = e1.bind_gpu()
    panels, windows = study.inventory(gpu)
    table = physical.frames.groups()
    spec = study.design(table, windows, gpu)
    path = study.OUT/"receipts.json"
    source = e1.sha256_file(path)
    report = read(path)
    expected = {k for k,v in table.items() if v["panel"] in study.PANELS}
    check(read(study.OUT/"design.json") == spec and report["design"] == e1.sha256_file(study.OUT/"design.json")
          and set(report["cells"]) == expected and len(expected) == 36 and
          all(set(v["arms"]) == set(study.ARMS) for v in report["cells"].values()), "Incomplete panel")
    _, processor = study.learned.parent.tokens.preprocess()
    all_rows = {p: [] for p in study.PANELS}
    with h5py.File(study.diag.clips.SOURCE, "r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        scalers = physical.enc.scaling(archive, table)
        for w in TRAIN:
            model = fit.checkpoint(w, panels[str(w)])
            nets = {n: study.learned.restore(w,n) for n in study.learned.SPECS}
            frozen = [fit.hashes(m) for m in (model, *nets.values())]
            for key in sorted(expected):
                info = table[key]
                if info["weight"] != w:
                    continue
                panel = info["panel"]
                rows = verify_cell(model, nets, processor, scalers[panel], archive, pool, key, info,
                                   report["cells"][key])
                all_rows[panel].extend(rows)
                print("Checked actor cell", key, flush=True)
            check(frozen == [fit.hashes(m) for m in (model, *nets.values())], "Different policy weights")
            del nets, model
            gc.collect()
            torch.cuda.empty_cache()
    check(study.design(physical.frames.groups(), windows, gpu) == spec and e1.sha256_file(path) == source,
          "Inputs changed during audit")
    summary = {p: summarize(v) for p,v in all_rows.items()}
    passed = all(v["frozen"][study.PRIMARY]["contrast"]["mean"] > 0. for v in summary.values())
    study.diag.clips.save(OUT, dict(receipts=source, design=report["design"], records=all_rows,
                                    primary=study.PRIMARY, summary=summary, positive_both=passed), verify)
    print("Verified actor controls", len(study.ARMS), sum(map(len, all_rows.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    audit(args.verify, args.workers)
