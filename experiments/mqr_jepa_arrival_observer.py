"""Train a visual innovation observer only on the designated two-segment support."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_innovation_tokens as tokens
from mqr.jepa import arrival_observer as ao

fit, data, e1, clips = tokens.fit, tokens.data, tokens.e1, tokens.clips
PROTOCOL = ROOT/"analysis/mqr_jepa_innovation_observer_protocol.md"
CACHE = data.CACHE/"observer"
OUT = data.OUT/"observer"
SEED = 91729
BATCH = 64
EPOCHS = 2


def versions() -> dict:
    files = [Path(__file__), PROTOCOL, Path(ao.__file__), ROOT/"mqr/jepa/zero_fusion.py",
             Path(tokens.__file__), Path(fit.__file__), ROOT/"test_mqr_jepa_arrival_observer.py",
             ROOT/"test_mqr_jepa_observer_learning.py"]
    return {str(k.relative_to(ROOT)):e1.sha256_file(k) for k in files}


def inputs() -> tuple[dict, dict, dict]:
    design, raw = tokens.records()
    feats = read(tokens.OUT)
    check(feats["raw"] == e1.sha256_file(data.OUT/"raw.json")
          and set(feats["weights"]) == {str(k) for k in TRAIN}
          and feats["code"][str(Path(tokens.__file__).relative_to(ROOT))] == e1.sha256_file(Path(tokens.__file__)),
          "Unsigned or changed frozen inputs")
    return design, raw, feats


def features(weight: int, part: str, raw: dict, feats: dict, pilot: bool = False) -> dict:
    """No access to simulation labels, trial outcomes or evaluation starts."""
    if part not in data.PARTS or (pilot and part != "fit"):
        raise ValueError("Undeclared partition")
    arrays = {k:[] for k in ("original", "cls", "command", "prefix")}
    for key, sl in data.batches():
        if not key.startswith(part+"-"):
            continue
        signed = feats["weights"][str(weight)]["samples"][key]["values"]
        batch = fit.retrieve(data.CACHE/str(weight)/(key+".npz"), signed)
        batch["command"] = clips.load(data.CACHE/"command"/(key+".npy"), raw["samples"][key]["command"])
        for k, parts in arrays.items():
            x = batch[k]
            check(x.dtype == np.float32 and len(x) == sl.stop-sl.start and np.isfinite(x).all(),
                  "Invalid observation batch")
            parts.append(x)
        if pilot and len(arrays["command"]) == 4:
            break
    result = {k:torch.from_numpy(np.concatenate(x)) for k, x in arrays.items()}
    n = 256 if pilot else data.PARTS[part]
    check(result["original"].shape == result["cls"].shape == (n, 11, 192)
          and result["command"].shape == (n, 10, 10) and result["prefix"].shape == (n, 5, 192),
          "Missing or duplicated windows")
    return result


def create(weight: int, mode: str) -> ao.ArrivalObserver:
    torch.manual_seed(SEED+weight)
    return ao.ArrivalObserver(mode).to(fit.DEVICE)


def constants(x: dict, stats: dict) -> ao.Coordinates:
    """Fit calibration once, on GPU 0 in float64, then round constants to model precision."""
    mean, std = (torch.tensor(stats[k], dtype=torch.double, device=fit.DEVICE) for k in ("mean", "std"))
    return ao.Coordinates.fit(x["original"], x["cls"], x["command"], mean, std).float()


def restore(weight: int, name: str, capsule: dict) -> torch.nn.Module:
    is_basis = name == "basis"
    model = ao.Coordinates().to(fit.DEVICE) if is_basis else create(weight, name)
    params = fit.retrieve(CACHE/f"{weight}-{name}.npz", capsule["final"])
    model.load_state_dict({k:torch.from_numpy(v) for k, v in params.items()})
    check(fit.hashes(model) == capsule["final"], "Restored observer drift")
    return model.requires_grad_(False).eval()


def representation(c: ao.Coordinates, x: dict) -> dict:
    """Prepare targets outside the observer, retaining explicit time axes."""
    u = x["command"]
    return dict(visual=c.represent(x["original"], x["cls"]),
                imagined=(x["prefix"]-c.center_z)/c.scale_z,
                known=u[:, :5].clone(),
                target=ao.relative(u[:, 5:], c.mean, c.std).sum(1))


def outputs(model: ao.ArrivalObserver, c: ao.Coordinates, x: dict,
            method: str = "keep") -> tuple[ao.Forecast, ao.Decision]:
    """Fit-sequence simulation using only the allowed inputs at each time."""
    z, u = x["visual"], x["known"]
    a = z[:, 0].clone()
    pred = model.forecast(a, x["imagined"], u, method)
    boundary = model.boundary(c, a, pred, u, method)
    result = model.arrive(c, boundary, z[:, 5].clone(), z[:, 10].clone(), u[:, 4], method)
    return pred, result


def losses(model: ao.ArrivalObserver, x: dict, pred: ao.Forecast, out: ao.Decision) -> dict:
    """Only after both predictions are submitted may the teacher answer affect weights."""
    cmd = (out.total-x["target"]).square().mean()/25.
    aux = (pred.predicted-model.features(x["visual"][:, 1:6])).square().mean()
    penalty = out.increment.square().mean()/25.
    total = cmd+.01*penalty
    if model.mode != "no_aux":
        total = total+aux
    return dict(command=cmd, observation=aux, increment=penalty, total=total)


def step(net: ao.ArrivalObserver, c: ao.Coordinates, x: dict, opt: torch.optim.Optimizer,
         index: int) -> dict:
    opt.zero_grad(set_to_none=True)
    predictions, decision = outputs(net, c, x)
    if not index:
        check(torch.equal(decision.total, decision.nominal)
              and torch.equal(predictions.predicted, predictions.baseline), "Non-neutral insertion")
    values = losses(net, x, predictions, decision)
    record = dict(size=len(x["target"]), command=digest(decision.total.detach().cpu().numpy()),
                  forecast=digest(predictions.predicted.detach().cpu().numpy()),
                  loss={k:float(v.detach()) for k, v in values.items()})
    values["total"].backward()
    if net.mode in ao.ISOLATED:
        for tag, modules in (("prediction", (net.encoder, net.observation)), ("action", (net.read, net.output))):
            subset = [p for module in modules for p in module.parameters()]
            record[tag+"_gradient"] = float(torch.nn.utils.clip_grad_norm_(
                subset, 1., foreach=False, error_if_nonfinite=True))
    else:
        record["gradient"] = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1., foreach=False,
                                                                 error_if_nonfinite=True))
    record["encoder_grad"] = float(net.encoder.weight.grad.norm())
    record["visual_grad"] = float(net.observation.weight.grad.norm())
    opt.step()
    return record


def train(weight: int, mode: str, c: ao.Coordinates, x: dict, pilot: bool, verify: bool) -> dict:
    net = create(weight, mode)
    before = fit.hashes(net)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.001, foreach=False)
    trace = []
    for epoch in range(EPOCHS):
        for i in range(0, len(x["visual"]), BATCH):
            group = {k:v[i:i+BATCH] for k, v in x.items()}
            trace.append(dict(epoch=epoch, start=i, **step(net, c, group, opt, len(trace))))
    check(len(trace) == (8 if pilot else 128) and trace[0]["encoder_grad"] == 0
          and trace[1]["encoder_grad"] > 0 and trace[1]["visual_grad"] > 0,
          "Disconnected memory or unexpected first-step gradient")
    final = (fit.hashes(net) if pilot else
             fit.retain(CACHE/f"{weight}-{mode}.npz", fit.state(net), verify))
    check(final == fit.hashes(net) and final["encoder.weight"] != before["encoder.weight"]
          and final["output.weight"] != before["output.weight"], "A trainable block never changed")
    return dict(mode=mode, weight=weight, seed=SEED+weight, initial=before, final=final, trace=trace,
                parameters=sum(p.numel() for p in net.parameters()))


def records() -> dict:
    record = read(OUT/"training.json")
    check(record["versions"] == versions() and record["features"] == e1.sha256_file(tokens.OUT)
          and set(record["weights"]) == {str(w) for w in TRAIN}, "Different training design")
    for w in TRAIN:
        row = record["weights"][str(w)]
        check(set(row) == {"basis", *ao.MODES}, "Missing trained arm")
        for name, key in row.items():
            path = OUT/"fits"/f"{w}-{name}.json"
            check(e1.sha256_file(path) == key, "Fit capsule changed")
            row[name] = read(path)
    return record


def run(verify: bool, pilot: bool) -> None:
    gpu = fit.bind()
    design, raw, feats = inputs()
    check(feats["gpu"] == gpu, "Different feature and training GPU")
    plan = dict(gpu=gpu, features=e1.sha256_file(tokens.OUT), versions=versions(), batch=BATCH,
                epochs=EPOCHS, training=data.PARTS["fit"], lr=.001, decay=.001, clip=1., weights={})
    for w in TRAIN:
        x = {k:v.to(fit.DEVICE) for k, v in features(w, "fit", raw, feats, pilot).items()}
        c = constants(x, design["normalization"])
        basis = fit.hashes(c)
        features_now = representation(c, x)
        row = plan["weights"][str(w)] = {}
        previous = None
        for mode in ("basis", *ao.MODES):
            if mode == "basis":
                result = dict(final=basis, weight=w, mode=mode)
                if not pilot:
                    check(fit.retain(CACHE/f"{w}-basis.npz", fit.state(c), verify) == basis,
                          "Calibration changed before learning")
            else:
                result = train(w, mode, c, features_now, pilot, verify)
            if mode in ao.ISOLATED:
                current = {k:v for k, v in result["final"].items() if k.startswith(("encoder.", "observation."))}
                check(previous is None or previous == current, "Command loss affected independent predictor")
                previous = current
            check(fit.hashes(c) == basis, "Changed frozen feature or inverse")
            if not pilot:
                path = OUT/"fits"/f"{w}-{mode}.json"
                clips.save(path, result, verify)
                row[mode] = e1.sha256_file(path)
                restore(w, mode, result)
            print("Checked arrival fit", w, mode, flush=True)
        if pilot:
            print("Checked training connectivity", w, len(ao.MODES), flush=True)
            return
        del x, c, features_now
        gc.collect()
        torch.cuda.empty_cache()
    clips.save(OUT/"training.json", plan, verify)
    print("Verified arrival training", len(records()["weights"]), len(ao.MODES), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.verify, args.pilot)
