"""Independent encoder and innovation replay for activity on controlled PushT branches."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_predictor_forecasts as prior
from analysis import mqr_jepa_twins_scores as scores
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_motion_twins as run

OUT,CACHE,sha = run.OUT,run.CACHE,run.sha
fit,train,old = run.fit,run.train,run.run


@torch.no_grad()
def rebuild_frames(model, data, z: np.ndarray, commands: np.ndarray) -> np.ndarray:
    """Recover all labels from native steps. Use the training transform and explicit CLS selection."""
    pre,_ = fit.tokens.preprocess()
    plan,_ = run.physics.run.manifests()
    scale = plan["normalization"]
    mean,std = (np.asarray(scale[k],np.float32) for k in ("mean","std"))
    labels = []
    offset = 0
    for batch in run.batches(data):
        a = batch["actions"]
        n = len(a)
        check(np.array_equal(((a-mean)/std).reshape(n,4,5,10), commands[offset:offset+n]),
              "Physical actions do not match network commands")
        images = batch["pixels"].reshape(-1,224,224,3)
        expected = z[offset:offset+n].reshape(-1,192)
        for i in range(0,len(images),16):
            pixels = torch.as_tensor(images[i:i+16]).movedim(3,1)
            values = pre(dict(pixels=pixels))["pixels"].float().contiguous().to(fit.DEVICE)
            vectors = model.encoder(values,interpolate_pos_encoding=True).last_hidden_state[:,0]
            encoded = model.projector(vectors)
            check(np.array_equal(encoded.cpu().numpy(),expected[i:i+16]), "Changed future image encoder")
        labels.append(batch["state"][:,:,5::5])
        offset += n
        print("Rebuilt order labels",offset,flush=True)
    check(offset == len(z), "Missing image labels")
    return np.concatenate(labels)


def check_inputs(w: int, panel: dict, raw: dict, pilot: bool, saved: dict) -> None:
    data = fit.features(w,"fit" if pilot else "evaluation",panel,raw,pilot)
    n = 4 if pilot else 372
    index = np.arange(n)
    for j in range(4):
        starts = data["original"][index^(j//2),0].numpy()
        u = data["command"][:n,:5].numpy().copy()
        if j % 2:
            u[:,[1,2]] = u[:,[2,1]]
        check(np.array_equal(saved["start"][:,j],starts)
              and np.array_equal(saved["commands"][:,j],u), "Unexpected inputs")
    run.validate({k:saved[k] for k in old.MATCHED},n)


@torch.no_grad()
def check_corrections(model, w: int, manifest: dict, saved: dict, pilot: bool) -> dict:
    checks = {}
    for k in old.MATCHED:
        spec = old.VARIANTS[k]
        kind = "frozen" if k=="frozen" else train.RECIPES[spec.trained][0]
        weights = {} if k=="frozen" else train.parameters(w,spec.trained,manifest)[1]
        z,u,y = [torch.as_tensor(saved[name],device=fit.DEVICE).flatten(0,1)
                 for name in ("start","commands",k)]
        stats = {}
        for i in range(0,len(z),16):
            cut = slice(i,i+16)
            errors = old.checked.correction(model,z[cut],u[cut],y[cut],weights,kind,spec.intervention)
            for key,err in errors.items():
                stats[key] = max(stats.get(key,0.),err)
        if not pilot:
            prior_record = read(old.OUT)["weights"][str(w)][k]
            reference = fit.retrieve(old.CACHE/f"{w}-{k}.npz",prior_record)["roll"][:,:5]
            # Original 372-source call ends in a group of four instead of sixteen.
            delta = float(abs(reference-saved[k][:,0]).max())
            check(delta < 2.e-5, "Different original forecast under identical inputs")
            stats["same_order_max"] = delta
        checks[k] = stats
        print("Rebuilt order prediction",w,k,flush=True)
    return checks


def evaluate_panel(w: int, panel: dict, raw: dict, s: np.ndarray, saved: dict, pilot: bool,
                   verify: bool) -> tuple:
    if pilot:
        first = "fit-000"
        values = run.clips.load(run.clips.CACHE/str(w)/"original"/(first+".npy"),
                                panel["samples"][first]["original"])
        labels = scores.state_axes(run.clips.load(run.clips.CACHE/"state"/(first+".npy"),
                                                  raw["samples"][first]["state"]))
        check(len(values) == len(labels) == 64, "Unpaired pilot labels")
    else:
        values = fit.features(w,"probe",panel,raw)["original"].numpy()
        labels = prior.target("probe",raw)
        check(len(values) == len(labels) == 384, "Changed physical probe set")
    probe = scores.StateProbe.fit(values,labels)
    truth = saved["truth"][:,:,1:]
    target = scores.state_target(s,probe)
    predictions = {**{k:saved[k] for k in old.MATCHED}, "null":np.zeros_like(truth), "image":truth}
    summary,rows,signatures = {},{},{}
    for k,y in predictions.items():
        report,measurements = scores.panel(truth,y,target,probe)
        rows[k] = measurements
        summary[k] = report
        if not pilot:
            contents = {f"{label}_{field}":v for label,parts in measurements.items()
                        for field,v in parts.items()}
            signatures[k] = fit.retain(CACHE/"rows"/f"{w}-{k}.npz",contents,verify)
    check(np.array_equal(rows["null"]["latent"]["mse"],rows["null"]["latent"]["energy"])
          and not rows["image"]["latent"]["mse"].any(), "Invalid measurement controls")
    return dict(probe=digest(probe.coefficients), labels=digest(target), rows=signatures,
                summary=summary),rows


def audit(verify: bool, pilot: bool) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    training = old.trained(gpu)
    inventory = read(fit.tokens.OUT)
    origins,raw,data = run.archive(pilot)
    reference = run.setup(pilot)
    output = dict(weights={})
    if not pilot:
        source = OUT/"forecasts.json"
        record = read(source)
        output["receipt"] = sha(source)
        check(read(OUT/"forecasts.verified.json") == {"record":sha(source)}
              and record["setup"] == reference and record["gpu"] == gpu and record["origins"] == origins
              and set(record["weights"]) == set(map(str,TRAIN)), "Wrong or incomplete submission")
    results = {}
    with sdpa_kernel_context("math"):
        for w in TRAIN[:1] if pilot else TRAIN:
            tag = str(w)
            panel = inventory["weights"][tag]
            model = fit.checkpoint(w,panel)
            before = fit.hashes(model)
            if pilot:
                saved = run.produce(model,old.nets(w,training),w,panel,raw,data,True)
            else:
                saved = fit.retrieve(CACHE/f"forecast-{w}.npz",record["weights"][tag])
            check_inputs(w,panel,raw,pilot,saved)
            checks = check_corrections(model,w,training,saved,pilot)
            state = rebuild_frames(model,data,saved["truth"],saved["commands"])
            check(before == fit.hashes(model), "Model changed during replay")
            info,results[tag] = evaluate_panel(w,panel,raw,state,saved,pilot,verify)
            output["weights"][tag] = dict(info,checks=checks)
            del model,saved
            torch.cuda.empty_cache()
    if not pilot:
        output["comparisons"] = scores.compare(results,TRAIN)
        check(reference == run.setup(False) and output["receipt"] == sha(source), "Changed experiment")
        run.clips.save(OUT/"scores.json",output,verify)
        if verify:
            run.clips.save(OUT/"scores.verified.json",dict(record=sha(OUT/"scores.json")),False)
    print("Verified order responses",len(origins),len(old.MATCHED),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--pilot",action="store_true")
    mode.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    audit(args.verify,args.pilot)
