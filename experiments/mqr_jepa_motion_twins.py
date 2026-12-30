"""Freeze real action-order counterfactuals and motion forecasts in common visual coordinates."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_twins_physics as physics
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_motion_content as run

OUT, CACHE = physics.OUT, physics.CACHE
clips, sha, fit, train = physics.clips, physics.sha, run.fit, run.train
MICRO = 16


def setup(pilot: bool) -> dict:
    files = [Path(__file__), ROOT/"analysis/mqr_jepa_motion_twins.py",
             ROOT/"analysis/mqr_jepa_twins_scores.py", ROOT/"test_mqr_jepa_motion_twins.py",
             ROOT/"analysis/mqr_jepa_predictor_content.py", physics.run.PROTOCOL, fit.tokens.OUT, run.OUT]
    if not pilot:
        files += [OUT/x for x in ("physics.json", "physics.verified.json", "replay.json",
                                   "replay.verified.json")]
    return dict(versions={**run.design()["code"], **{str(p.relative_to(ROOT)):sha(p) for p in files}},
                physics=physics.run.setup(), micro=MICRO, methods=list(run.MATCHED))


def archive(pilot: bool) -> tuple:
    plan, raw = physics.run.manifests()
    if pilot:
        orig, s, _, a = physics.run.initial(True)
        return orig, raw, [physics.run.simulate(s, a, 0)]
    book = physics.physics()
    replay = read(OUT/"replay.json")
    check(read(OUT/"replay.verified.json") == {"record":sha(OUT/"replay.json")}
          and replay["record"] == sha(OUT/"physics.json")
          and {k:v["replay"] for k,v in replay["shards"].items()} == book["shards"],
          "Incomplete or changed physical replay")
    check(book["origins"] == plan["windows"][4480:] == read(run.OUT)["origins"],
          "Different evaluation origins")
    return book["origins"], raw, book


def batches(data):
    """Return physical panels in source-pair order. No model receives these panels."""
    if isinstance(data, list):
        yield from data
    else:
        for i in range(0, 372, 12):
            yield physics.shard(i, data)


def inputs(z: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[B,192] and [B,5,10] -> each initial view crossed with both command orders."""
    n = len(z)
    check(n > 0 and n%2 == 0 and z.shape == (n,192) and u.shape == (n,5,10)
          and np.isfinite(z).all() and np.isfinite(u).all()
          and z.dtype == u.dtype == np.float32, "Need paired starts and commands")
    partner = z[np.arange(n)^1]
    alt = u[:,[0,2,1,3,4]]
    return np.stack((z,z,partner,partner),1), np.stack((u,alt,u,alt),1)


def validate(values: dict, n: int) -> None:
    check(set(values) == set(run.MATCHED), "Incomplete order test")
    for y in values.values():
        check(y.shape == (n,4,5,192) and np.isfinite(y).all() and y.dtype == np.float32,
              "Invalid forecast")
        check(np.array_equal(y[:,::2,0], y[:,1::2,0]), "Future action in first prediction")
    check(np.array_equal(values["ring_off"], values["frozen"])
          and np.array_equal(values["ring"][:,:,:2], values["ring_swap"][:,:,:2])
          and np.array_equal(values["ring"][:,:,0], values["ring_reset"][:,:,0]),
          "Ablation reached the prefix")


@torch.inference_mode()
def predict(model, readers: dict, start: np.ndarray, commands: np.ndarray) -> dict:
    """The encoder's original starting vectors and the five outgoing commands are the only inputs."""
    z = torch.from_numpy(start.reshape(-1,192)).to(fit.DEVICE)
    u = torch.from_numpy(commands.reshape(-1,5,10)).to(fit.DEVICE)
    result = {}
    for name in run.MATCHED:
        spec = run.VARIANTS[name]
        net = readers[spec.trained]
        parts = []
        for i in range(0,len(z),MICRO):
            x, a = z[i:i+MICRO], u[i:i+MICRO]
            y = net.imagine(model,x,a,spec.intervention)
            if name == "frozen":
                check(torch.equal(y,train.original_roll(model,x,a)), "Upstream mismatch")
            parts.append(y.cpu().numpy())
        result[name] = np.concatenate(parts).reshape(len(start),4,5,192)
        print("Submitted order forecast",name,flush=True)
    validate(result,len(start))
    return result


@torch.inference_mode()
def encode(model, pixels: np.ndarray, pre, processor) -> np.ndarray:
    """True future images for scoring, using the original preprocessor and unmodified encode()."""
    check(pixels.ndim == 6 and pixels.shape[1:] == (4,6,224,224,3)
          and pixels.dtype == np.uint8, "Bad physical images")
    rgb = pixels.reshape(-1,224,224,3)
    outputs = []
    for i in range(0,len(rgb),MICRO):
        x = rgb[i:i+MICRO]
        train_x = pre({"pixels":torch.from_numpy(x).permute(0,3,1,2)})["pixels"]
        test_x = processor._prepare_info({"pixels":x[:,None]})["pixels"]
        check(torch.equal(train_x,test_x[:,0]), "Different image preprocessing")
        y = model.encode(dict(pixels=test_x.contiguous().to(fit.DEVICE)))["emb"]
        outputs.append(y[:,0].cpu().numpy())
    z = np.concatenate(outputs).reshape(len(pixels),4,6,192)
    check(np.isfinite(z).all() and np.array_equal(z[:,::2,:2],z[:,1::2,:2])
          and np.array_equal(z[:,:2,0], z[np.arange(len(z))^1,2:,0]), "Different shared visual prefix")
    return z


def produce(model, readers: dict, w: int, panel: dict, raw: dict, data, pilot: bool) -> dict:
    n = 4 if pilot else 372
    batch = fit.features(w,"fit" if pilot else "evaluation",panel,raw,pilot)
    z,u = inputs(batch["original"][:n,0].numpy(), batch["command"][:n,:5].numpy())
    forecasts = predict(model,readers,z,u)
    pre,processor = fit.tokens.preprocess()
    truth = np.concatenate([encode(model,shard["pixels"],pre,processor) for shard in batches(data)])
    return dict(start=z, commands=u, **forecasts, truth=truth)


def submit(verify: bool, pilot: bool) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    training = run.trained(gpu)
    origins,raw,data = archive(pilot)
    inventory = read(fit.tokens.OUT)
    check(inventory["gpu"] == gpu and inventory["raw"] == physics.run.SOURCE, "Changed upstream cache")
    record = dict(setup=setup(pilot), gpu=gpu, origins=origins, weights={})
    with sdpa_kernel_context("math"):
        for w in TRAIN[:1] if pilot else TRAIN:
            panel = inventory["weights"][str(w)]
            check(panel["weights"] == training["weights"][str(w)]["upstream"], "Changed JEPA")
            model = fit.checkpoint(w,panel)
            readers = run.nets(w,training)
            before = [fit.hashes(n) for n in (model,*readers.values())]
            result = produce(model,readers,w,panel,raw,data,pilot)
            check(before == [fit.hashes(n) for n in (model,*readers.values())], "Model mutation")
            if not pilot:
                record["weights"][str(w)] = fit.retain(CACHE/f"forecast-{w}.npz",result,verify)
            print("Submitted order panel",w,flush=True)
            del model,readers,result
            torch.cuda.empty_cache()
    check(record["setup"] == setup(pilot), "Selection changed")
    if not pilot:
        clips.save(OUT/"forecasts.json",record,verify)
        if verify:
            clips.save(OUT/"forecasts.verified.json",dict(record=sha(OUT/"forecasts.json")),False)
    print("Verified order predictions",len(origins),len(run.MATCHED),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--pilot",action="store_true")
    mode.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    submit(args.verify,args.pilot)
