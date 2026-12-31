"""Matched refits with the temporal feedback key replaced throughout visual memory training."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_visual_port as training
from mqr.jepa import visual_keys as keys

vp, seal, archive, data = training.vp, training.seal, training.archive, training.data


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        p = data.native.CACHE/"keys"/f"trial{pilot}"
        return p, p/"arrays"
    return data.native.OUT/"keys", data.native.CACHE/"keys"


def spec(pilot: int, gpu: str) -> tuple:
    trial = int(bool(pilot))
    dataset = training.Dataset(trial, gpu)
    parent, _ = training.paths(trial)
    cfg = training.design(trial, gpu, dataset)
    sub = signed(parent/"submitted.json")
    audit = signed(parent/"audit.json")
    check(cfg == read(parent/"design.json") and sub["design"] == sha(parent/"design.json") and
          audit["submitted"] == sha(parent/"submitted.json"), "Unverified parent training")
    files = (Path(__file__), Path(keys.__file__), ROOT/"analysis/mqr_jepa_visual_keys_protocol.md",
             ROOT/"analysis/mqr_jepa_visual_keys.py", ROOT/"test_mqr_jepa_visual_keys.py")
    design = dict(pilot=pilot, gpu=gpu, source=sha(parent/"audit.json"), data=dataset.identity,
                  steps=cfg["steps"], seeds=cfg["seeds"], control=bool(audit["advance"]),
                  variants={k: list(v) for k, v in keys.VARIANTS.items()},
                  files={str(k.relative_to(ROOT)): sha(k) for k in files})
    return design, dataset


def original(pilot: int, seed: int, kind: str) -> tuple:
    parent, cache = training.paths(int(bool(pilot)))
    key = f"{seed}-{kind}"
    s = signed(parent/"submitted.json")
    item, review = parent/"fits"/(key+".json"), parent/"checks"/(key+".json")
    r = signed(item)
    check(s["items"][key] == sha(item) == signed(review)["parent"]
          and signed(parent/"audit.json")["checks"][key] == sha(review) and
          r["design"] == s["design"] and r["key"] == key, "Wrong reference fit")
    return cache, r


def training_inputs(batch: dict, device: str) -> tuple:
    """Vary beta alone and share identical features, targets, optimizer and sampling schedule."""
    x, u, y = training.training(batch, device)
    histories = [training.observed(batch, j, device) for j in range(5)]
    merged = vp.History(*(torch.cat(v) for v in zip(*histories, strict=True)))
    beta = {k: keys.features(merged, k).beta for k in keys.KEYS}
    check(torch.equal(x.beta, keys.features(merged, "ring").beta), "Changed initial grouping")
    return {k: x._replace(beta=b) for k, b in beta.items()}, u, y


@torch.inference_mode()
def evaluate(learner, model: vp.Observer, dev: dict, key: str, scale: np.ndarray) -> dict:
    x = keys.features(training.observed(dev, 0), key)
    memory = model.estimate(x)
    q = training.conditions(dev, scale, memory.residual)
    u = torch.as_tensor(dev["commands"][:, 25:30], device=q.device, dtype=torch.float)
    short = model.predict(x, memory, u)
    far = torch.cat([training.rollout(learner, z, v) for z, v in
                     zip(x.measured.split(128), q.split(128), strict=True)])
    d = dict(beta=x.beta, path=memory.path, current=memory.current, residual=memory.residual, near=short, far=far)
    check(all(t.isfinite().all().item() for t in d.values()), "Nonfinite forecasts")
    return {k: v.cpu().numpy() for k, v in d.items()}


def main() -> None:
    from stable_worldmodel.wm.utils import load_pretrained
    args, gpu = data.previous.options(), data.visual.setup()
    cfg, dataset = spec(args.pilot, gpu)
    root, cache = paths(args.pilot)
    seal(root/"design.json", cfg, False)
    x, u, y = training_inputs(dataset.load("fit"), training.DEVICE)
    dev = dataset.load("dev")
    learner = load_pretrained(str(data.native.WEIGHTS/"weights.pt")).eval().requires_grad_(False).cuda()
    check(archive.hashes(learner) == dataset.receipt["model"], "Wrong frozen model")
    records = {}
    for seed in cfg["seeds"]:
        order = training.schedule(len(u), seed, cfg["steps"])
        for label, (kind, key) in keys.VARIANTS.items():
            name = f"{seed}-{label}"
            file = root/"fits"/(name+".json")
            ready = file.with_suffix(".verified.json") if args.verify else file
            _, ref = original(args.pilot, seed, kind)
            check(digest(order) == ref["schedule"], "Mismatched sample order")
            if not (args.resume and ready.exists()):
                net = training.create(kind, seed, x[key], y)
                check(archive.hashes(net) == ref["initial"], "Different starting weights")
                trace = training.train(net, x[key], u, y, order)
                weights = archive.retain(cache/(name+".npz"), dict(**archive.state(net), trace=trace), args.verify)
                forecast = evaluate(learner, net.eval(), dev, key, dataset.scale)
                result = archive.retain(cache/(name+"-out.npz"), forecast, args.verify)
                seal(file, dict(design=sha(root/"design.json"), name=name, schedule=digest(order),
                                train_key=digest(x[key].beta.cpu().numpy()), fit=weights, result=result,
                                parameters=sum(p.numel() for p in net.parameters())), args.verify)
                print("Submitted independent time key", name, flush=True)
                del net
            record = signed(file) if args.verify else read(file)
            check(record["design"] == sha(root/"design.json") and record["name"] == name
                  and record["parameters"] == ref["parameters"] and record["schedule"] == ref["schedule"],
                  "Mismatched control")
            records[name] = sha(file)
    check(archive.hashes(learner) == dataset.receipt["model"], "Changed backbone")
    seal(root/"submitted.json", dict(design=sha(root/"design.json"), fits=records), args.verify)


if __name__ == "__main__":
    main()
