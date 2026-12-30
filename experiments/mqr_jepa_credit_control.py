"""Run real PushT controls after next-action supervision using E1 Direct."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_credit_forecasts as forecast
from experiments import mqr_jepa_motion_control as original
from experiments import mqr_jepa_staged_clear as restricted

fit, train, sha = forecast.fit, forecast.train, forecast.sha
ARMS, SPECS = forecast.ARMS, forecast.VARIANTS
OUT, CACHE = train.OUT / "control", train.CACHE / "control"
physical, clips = original.physical, train.clips
PANELS = original.PANELS
FAMILY = ("frozen","stop_ring","gru","instant","ring_reset","ring_swap")


def folders(pilot: bool) -> tuple[Path,Path]:
    return (CACHE / "pilot", CACHE / "pilot") if pilot else (OUT,CACHE / "native")


def design(gpu: str, table: dict, plan: dict) -> dict:
    files = [Path(__file__),Path(original.__file__),Path(restricted.__file__),
             ROOT/"analysis/mqr_jepa_credit_control.py", ROOT/"test_mqr_jepa_credit_control.py",
             original.OUT/"design.json", original.OUT/"receipts.json", forecast.OUT/"scores.json"]
    ancestor = original.design(gpu,table,plan["windows"])
    check(ancestor == read(original.OUT/"design.json") and
          train.verified.verified(forecast.OUT/"scores.json")["submitted"] == sha(forecast.OUT/"submitted.json")
          and read(original.OUT/"receipts.json")["design"] == sha(original.OUT/"design.json"),
          "Changed previous controls or unverified forecast panel")
    return dict(forecasts=forecast.design(gpu), code={str(p.relative_to(ROOT)):sha(p) for p in files},
                arms=list(ARMS), primary="ring", comparisons=list(FAMILY), origins=ancestor["origins"])


def prefix(name: str, traces: dict, reports: dict) -> None:
    """A write can affect only the next action, on matching inputs."""
    x = traces[name]
    pairs = [("frozen",1)]
    if name in ("ring_reset","ring_swap"):
        pairs.append(("ring",2 if name == "ring_reset" else 3))
    for baseline, count in pairs:
        y = traces[baseline]
        a,b = (reports[key]["receipt"]["calls"] for key in (name,baseline))
        check(a[0]["inputs"] == b[0]["inputs"] and np.array_equal(x["first"][:,:count],y["first"][:,:count])
              and np.array_equal(x["prefix"][:2+5*count],y["prefix"][:2+5*count]), "Noncausal action")
        if len(a) == len(b) == 2 and a[1]["inputs"] == b[1]["inputs"] and np.array_equal(x["slots"],y["slots"]):
            check(np.array_equal(x["second"][:,:count],y["second"][:,:count]), "Noncausal replan")
    if name == "ring_off":
        check(reports[name] == reports["frozen"] and all(digest(x[k]) == digest(v)
              for k,v in traces["frozen"].items()), "Off did not restore original plan")


def validate_baselines(cell: dict, earlier: dict) -> None:
    check(set(cell["arms"]) == set(ARMS) and cell["origins"] == earlier["origins"]
          and cell["scale"] == earlier["scale"], "Incomplete control panel")
    for name in ("frozen","stop_ring","stop_gru","stop_instant"):
        check(cell["arms"][name] == earlier["arms"][name.removeprefix("stop_")],
              "Blocked fit changed deployed actions")


def collect(model, nets: dict, pre, scaler, archive, pool, cache: Path, key: str, meta: dict,
            verify: bool) -> dict:
    base = physical.baseline(key,meta)
    source = original.camera.inputs(archive,base["starts"])
    scale = np.stack([scaler.mean_,scaler.scale_])
    check(digest(source[-1]) == base["trace"]["initial_history_sha256"]
          and digest(scale) == base["trace"]["action_statistics_sha256"], "Different history or scaler")
    reports, traces = {}, {}
    for name,spec in SPECS.items():
        policy = nets[spec.trained]
        def solve(rgb, goal, previous):
            return original.solve(model,policy,spec,pre,scaler,rgb,goal,previous)
        evidence, data = physical.fork(solve,source,meta["draw"],scale,pool)
        if name == "frozen":
            physical.check_baseline(base,evidence,data)
        signatures = fit.retain(cache/key/(name+".npz"),data,verify)
        reports[name] = dict(receipt=evidence,arrays=signatures)
        traces[name] = data
        prefix(name,traces,reports)
        print("Submitted actor credit plan",key,name,flush=True)
    return dict(origins=base["starts"],scale=scale.tolist(),arms=reports)


@contextmanager
def environment(workers: int):
    import h5py
    import hdf5plugin  # noqa: F401
    from sdpa_policy import sdpa_kernel_context
    with h5py.File(clips.SOURCE,"r") as archive, sdpa_kernel_context("math"), \
            ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        yield archive,pool


@torch.inference_mode()
def run(args) -> None:
    gpu = original.e1.bind_gpu()
    table = original.frames.groups()
    book = forecast.trained(gpu)
    inventory,_,plan,_ = train.inputs(gpu)
    spec = design(gpu,table,plan)
    folder,cache = folders(args.pilot)
    clips.save(folder/"design.json",spec,args.verify)
    _,pre = fit.tokens.preprocess()
    scale = original.cached.scaling(None,table)
    expected = read(original.OUT/"receipts.json")["cells"]
    keys = original.keys(table,args.pilot)
    report = dict(design=sha(folder/"design.json"),cells={})
    with environment(args.workers) as (archive,pool):
        for w in TRAIN:
            model = fit.checkpoint(w,inventory["weights"][str(w)])
            nets = forecast.nets(w,book)
            hashes = [fit.hashes(n) for n in (model,*nets.values())]
            for key in keys:
                meta = table[key]
                if meta["weight"] != w:
                    continue
                view = restricted.selected(archive,expected[key]["origins"])
                item = collect(model,nets,pre,scale[meta["panel"]],view,pool,cache,key,meta,args.verify)
                validate_baselines(item,expected[key])
                report["cells"][key] = item
                check(hashes == [fit.hashes(n) for n in (model,*nets.values())],"Control parameters changed")
            del model,nets
            torch.cuda.empty_cache()
            if args.pilot:
                break
    check(spec == design(gpu,original.frames.groups(),plan) and book == forecast.trained(gpu)
          and set(keys) == set(report["cells"]), "Changed or partial controls")
    train.verified.seal(folder/"receipts.json",report,args.verify)
    print("Verified actor credit controls",len(keys),len(ARMS),flush=True)


if __name__ == "__main__":
    run(original.launch(__doc__))
