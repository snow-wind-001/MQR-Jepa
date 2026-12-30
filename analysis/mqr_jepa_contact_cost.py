"""Time whole INTACT contact plans and just the correction on previously used fit sources."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import gc
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_adjoint_cost as timing
from analysis import mqr_jepa_contact_tangent as agreement
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_contact_repeat as ref
from experiments import mqr_jepa_development_scale as normalization
from mqr.jepa import contact_schedule as schedule
from mqr.jepa import contact_tangent as tangent

e1, fit, run, sha = ref.e1, ref.fit, ref.previous, ref.sha
OUT = agreement.OUT
ARMS = ("direct", "actuator", "gpu_ring", "cpu_ring", "tangent", "gpu_gru")
REFERENCE = dict(direct="direct", actuator="actuator", gpu_ring="ring", cpu_ring="ring",
                 tangent="ring", gpu_gru="gru")
SCOPES, BATCHES, TRIALS = ("correction","images"), (1,100), ("a","b")
WARMUP, REPEAT = 3, 18


def order(trial: str, block: int) -> tuple:
    """Balance every position. Swap the full sequence within the same block across trials."""
    check(0 <= block < REPEAT and trial in TRIALS, "Wrong sample")
    n = block % len(ARMS)
    v = ARMS[n:]+ARMS[:n]
    return v if trial == "a" else v[::-1]


def version() -> dict:
    files = (agreement.DESTINATION, Path(__file__), Path(timing.__file__), Path(ref.__file__),
             Path(run.scene.__file__), Path(run.scene.region_masks.__file__),
             ROOT/"test_mqr_jepa_contact_cost.py", run.scene.trained.OUT/"decoders.json",
             Path(normalization.__file__))
    return {**agreement.versions(), **{str(p.relative_to(ROOT)):sha(p) for p in files}}


def inputs(manifest: dict, raw: dict, receipts: dict) -> tuple:
    """Training actions at strictly negative offsets. Never infer causal commands from a later frame."""
    import h5py
    import hdf5plugin  # noqa: F401

    setting = manifest["normalization"]
    stats = np.asarray([setting["mean"],setting["std"]], dtype=np.float64)
    scale = normalization.restore(stats,digest(stats))
    rgb = timing.examples(raw)
    source = manifest["windows"][:len(rgb)]
    previous = np.zeros((len(source),5,2),np.float32)
    with h5py.File(timing.clips.SOURCE,"r") as archive:
        for i,(e,t) in enumerate(source):
            j = int(np.asarray(archive["ep_offset"][e]).item())+t
            if t:
                n = min(5,t)
                previous[i,-n:] = np.nan_to_num(archive["action"][j-n:j])
    expected = fit.features(TRAIN[0],"fit",receipts["weights"][str(TRAIN[0])],raw,pilot=True)
    transformed = scale.transform(previous.reshape(-1,2)).reshape(len(source),10)
    check(np.array_equal(expected["previous"][:len(source),0].numpy(), transformed),
          "Changed prehistory for training timings")
    return rgb, previous, scale, stats


@dataclass
class Assets:
    model: torch.nn.Module
    processor: object
    scale: object
    stats: np.ndarray
    limit: float
    nets: run.Networks
    cpu: schedule.cp.od.ObjectDynamics
    fast: tangent.TangentPath


def collect(weight: int, info: dict, gpu: str, processor, scale, stats: np.ndarray) -> Assets:
    nets = run.networks(weight,gpu)
    model = fit.checkpoint(weight,info)
    motion = nets.actuator.pair
    cpu = deepcopy(nets.readers["ring"]).cpu()
    return Assets(model,processor,scale,stats,float(np.sqrt(np.mean(stats[1]**2))),nets,cpu,
                  tangent.TangentPath(cpu,motion))


def fixed(s: Assets) -> list:
    return run.hashes(s.model,s.nets)+[fit.hashes(s.cpu)]


@torch.inference_mode()
def observe(s: Assets, frames: np.ndarray, previous: np.ndarray, arm: str) -> dict:
    """Only take the intermediate outputs used by this policy. Return all fields on the host."""
    model = s.model
    action = s.scale.transform(previous.reshape(-1,2)).reshape(len(frames),1,10)
    info = {k:s.processor._prepare_info({"pixels":frames[:,i:i+1]})["pixels"]
            for i,k in enumerate(("pixels","goal"))}
    info["action"] = torch.from_numpy(action)
    fields, tokens, latent, future = {}, [], [], []
    def spatial(_, args, out):
        tokens.append(out.last_hidden_state[:,1:])

    def save(_, args, result):
        latent.append(result)

    real = model.rollout_one_step

    def capture(*args,**kwargs):
        z,u = real(*args,**kwargs)
        future.append(z[:,-1])
        return z,u

    if arm == "direct":
        commands = model.get_action(info,horizon=5)
    else:
        handle = model.encoder.register_forward_hook(spatial)
        try:
            if arm == "actuator":
                commands = model.get_action(info,horizon=5)
            else:
                projected = model.projector.register_forward_hook(save)
                try:
                    with patch.object(model,"rollout_one_step",capture):
                        commands = model.get_action(info,horizon=5)
                finally:
                    projected.remove()
                fields.update(start=latent[0].cpu().numpy(),path=torch.stack(future,1).cpu().numpy())
        finally:
            handle.remove()
        net = s.nets.actuator.readers.networks["late"]
        for name, view in zip(("cls_late","goal_cls_late"), tokens, strict=True):
            masks = torch.cat([net.masks(v).cpu() for v in view.split(24)]).numpy()
            fields[name] = np.stack([run.scene.extract(pair) for pair in masks])
    fields["nominal"] = inverse_transform(commands.cpu().numpy(),s.stats)
    return fields

@torch.inference_mode()
def correct(s: Assets, fields: dict, previous: np.ndarray, arm: str) -> np.ndarray:
    """Include required copies, validation and the host-side physical command in every time."""
    u = fields["nominal"]
    if arm == "direct":
        return u
    if arm == "actuator":
        return run.base.commands(s.nets.actuator,fields,previous,u,"late",s.limit,"cpu")
    if arm == "tangent":
        return s.fast.decide(agreement.plan(fields,previous,s.limit)).numpy()
    if arm == "cpu_ring":
        p = agreement.plan(fields,previous,s.limit)
        net = s.cpu
    else:
        net = s.nets.readers[REFERENCE[arm]]
        arrays = (fields["cls_late"],fields["goal_cls_late"],previous,u,fields["start"],fields["path"])
        p = schedule.Plan(*(torch.as_tensor(v,device=fit.DEVICE) for v in arrays),s.limit)
    key = REFERENCE[arm]
    actions = schedule.decide(p,s.nets.actuator.pair,{key:net},(key,))[0][key]
    return actions.cpu().numpy()


def reference(s: Assets, frames: np.ndarray, previous: np.ndarray) -> tuple[dict,dict]:
    fields,_ = run.scene.observe(s.model,s.processor,s.scale,frames[:,0],frames[:,1],previous,
                                 s.nets.actuator.readers,run.STAGES)
    nominal = inverse_transform(fields["commands"],s.stats)
    values = ref.plans(s.nets,fields,previous,nominal,s.limit,("direct","actuator","ring","gru"),
                       fit.DEVICE)[0]
    return {**fields,"nominal":nominal}, {arm:digest(values[k]) for arm,k in REFERENCE.items()}


def measure(s: Assets, frames: np.ndarray, previous: np.ndarray, trial: str, pilot: bool) -> dict:
    fields, expected = reference(s,frames,previous)
    result = dict(plans=expected, samples={})
    for arm in ARMS:
        check(all(digest(arr) == digest(fields[k]) for k,arr in observe(s,frames,previous,arm).items()),
              "Different model or sensor outputs for "+arm)
    for scope in SCOPES:
        def once(arm: str):
            row = observe(s,frames,previous,arm) if scope == "images" else fields
            return correct(s,row,previous,arm)
        samples = []
        for i in range(1 if pilot else WARMUP):
            for arm in order(trial,i):
                check(digest(once(arm)) == expected[arm],"Different warmup actions in "+arm)
        for block in range(1 if pilot else REPEAT):
            for arm in order(trial,block):
                row,actual = timing.clock(lambda:once(arm))
                check(digest(actual) == expected[arm],"Different recorded actions in "+arm)
                samples.append(dict(block=block,name=arm,**row))
                del actual
        result["samples"][scope] = samples
    return result


def generate(trial: str, pilot: bool) -> None:
    gpu = e1.bind_gpu()
    import cv2
    from sdpa_policy import sdpa_kernel_context
    from threadpoolctl import threadpool_limits

    cv2.setNumThreads(1)
    check(torch.get_num_threads() == 1 and all(os.environ.get(k) == "1" for k in
          ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS")), "CPU thread policy")
    dest = OUT/f"timing_{trial}.json"
    check(trial in TRIALS and (pilot or not dest.exists()), "Repeated timing trial")
    result = read(agreement.DESTINATION)
    check(result["code"] == agreement.versions()
          and all(not r["plan"]["different"] for r in result["stats"].values()),"Numerical drift")
    receipts, raw, manifest = timing.study.forecast.training()
    rgb, previous, scale, stats = inputs(manifest,raw,receipts)
    _,processor = fit.tokens.preprocess()
    record = dict(code=version(), trial=trial, device=torch.cuda.get_device_name(), gpu=gpu,
                  images=digest(rgb), history=digest(previous), source=manifest["windows"][:len(rgb)],
                  stats=stats.tolist(), weights={})
    with sdpa_kernel_context("math"), threadpool_limits(limits=1):
        for w in TRAIN:
            assets = collect(w,receipts["weights"][str(w)],gpu,processor,scale,stats)
            start = fixed(assets)
            cells = record["weights"][str(w)] = {}
            for n in BATCHES:
                cells[str(n)] = measure(assets,rgb[:n],previous[:n],trial,pilot)
                print("Measured contact cost",w,n,flush=True)
            check(fixed(assets) == start, "Changed contact weights")
            del assets
            gc.collect()
            torch.cuda.empty_cache()
            if pilot:
                print("Verified timing pilot",len(ARMS),len(BATCHES))
                return
    check(record["code"] == version(), "Changed timing source")
    timing.clips.save(dest,record,False)
    print("Measured contact costs",trial)


def validate(samples: list, trial: str) -> dict:
    check(len(samples) == REPEAT*len(ARMS), "Missing timing record")
    values = {k:[] for k in ARMS}
    for block in range(REPEAT):
        for i,arm in enumerate(order(trial,block)):
            r = samples[block*len(ARMS)+i]
            check(r["name"] == arm and r["block"] == block and r["ns"]>0 and
                  0 < r["before"] <= r["peak"] and r["extra"] == r["peak"]-r["before"],"Broken timing")
            values[arm].append(r)
    return values


def summary(rows: list) -> dict:
    def vector(key: str, field: str = "ns") -> np.ndarray:
        return np.asarray([v[field] for r in rows for v in r[key]],dtype=np.int64)
    result = {}
    for k in ARMS:
        ns = vector(k)
        result[k] = dict(samples=len(ns), ms=np.quantile(ns/1.e6,[.1,.5,.9]).tolist(),
                         median_ratio={ref:float(np.median(ns/vector(ref))) for ref in ARMS},
                         cuda_extra=int(vector(k,"extra").max()),cuda_peak=int(vector(k,"peak").max()))
    return result


def report(verify: bool) -> None:
    paths = [OUT/f"timing_{t}.json" for t in TRIALS]
    trials = list(map(read,paths))
    a,b = trials
    check(a["code"] == version() and all(a[k] == b[k] for k in
          ("code","device","gpu","images","history","source","stats")) and
          all(t["trial"] == k and set(t["weights"]) == set(map(str,TRAIN))
              for k,t in zip(TRIALS,trials,strict=True)), "Mismatched experiment")
    stats = {}
    for n in BATCHES:
        samples = {s:[] for s in SCOPES}
        for w in TRAIN:
            left,right = [t["weights"][str(w)][str(n)] for t in trials]
            check(left["plans"] == right["plans"] and set(left["plans"]) == set(ARMS)
                  and len({left["plans"][k] for k,v in REFERENCE.items() if v == "ring"}) == 1,
                  "Changed action in a timing run")
            for scope in SCOPES:
                samples[scope].extend(validate(cell["samples"][scope],trial)
                                      for cell,trial in zip((left,right),TRIALS,strict=True))
        for scope,rows in samples.items():
            stats[f"{scope}-{n}"] = dict(all=summary(rows),a=summary(rows[0::2]),b=summary(rows[1::2]))
    timing.clips.save(OUT/"cost.json",dict(raw=[sha(p) for p in paths],stats=stats),verify)
    print("Verified contact costs",len(ARMS)*len(BATCHES)*len(TRAIN)*len(TRIALS)*len(SCOPES)*REPEAT)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--trial",choices=TRIALS)
    mode.add_argument("--pilot",action="store_true")
    mode.add_argument("--verify",action="store_true")
    options = cli.parse_args()
    if options.trial or options.pilot:
        generate(options.trial or "a",options.pilot)
    else:
        report(options.verify)
