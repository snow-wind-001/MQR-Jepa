"""Learn a patch readout without touching the original ViT, policy or JEPA predictor."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis import mqr_jepa_patch_teacher as labels
from experiments import mqr_jepa_patch_teacher as teacher

stream, sha, clips = teacher.stream, teacher.sha, teacher.clips
fit, rp, OUT, CACHE = stream.fit, stream.rp, stream.OUT, stream.CACHE
STEPS = 1200
LR = .002
DECAY = .001


def design() -> dict:
    files = (Path(__file__), stream.PROTOCOL, Path(rp.__file__), Path(stream.__file__),
             Path(teacher.__file__), Path(labels.__file__), ROOT/"test_mqr_jepa_patch_decoder.py",
             labels.OUT, teacher.OUT, OUT/"tokens.json")
    return dict(versions={str(p.relative_to(ROOT)):sha(p) for p in files}, lr=LR, decay=DECAY,
                steps=STEPS, positive_weight=3., rows=512, initialization=74021, patch_sampling=83167,
                stages=list(rp.STAGES), rules=list(teacher.RULES), fit=stream.keys("fit"))


def sources(gpu: str) -> tuple:
    targets = read(teacher.OUT)
    checked = read(labels.OUT)
    hidden = read(OUT/"tokens.json")
    check(checked["source"] == sha(teacher.OUT) and targets["design"] == teacher.sources()[0]
          and hidden["gpu"] == gpu and hidden["code"] == stream.versions()
          and set(hidden["records"]) == {str(w) for w in TRAIN}
          and hidden["sizes"] == stream.SETTINGS, "Spatial training prerequisites changed")
    return targets, hidden


def supervision(targets: dict, rule: str, pilot: bool = False) -> tuple[np.ndarray, torch.Tensor]:
    """Only packed pixels from the first four fit shards. No targets from probe or scoring."""
    check(rule in teacher.RULES, "Unknown segmentation target")
    keys = stream.keys("fit")[:1 if pilot else None]
    groups = [clips.load(teacher.path(k,rule), targets["samples"][k][rule]).reshape(-1,49) for k in keys]
    packed = np.concatenate(groups)
    foreground = np.empty((len(packed),2), dtype=bool)
    for i in range(0,len(packed),8192):
        foreground[i:i+8192] = teacher.unpack(packed[i:i+8192]).reshape(-1,2,196).any(-1)
    return packed, torch.from_numpy(foreground)


def features(hidden: dict, w: int, stage: str, pilot: bool = False) -> torch.Tensor:
    keys = stream.keys("fit")[:1 if pilot else None]
    archived = hidden["records"][str(w)]["samples"]
    x = np.concatenate([stream.get(w,k,archived[k]["signatures"],stage).reshape(-1,192) for k in keys])
    return torch.from_numpy(x)


@torch.no_grad()
def normalization(x: torch.Tensor, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Channel mean and global centered RMS. Bound temporary double precision storage."""
    if x.ndim != 2 or x.size(1) != 192 or not len(x):
        raise ValueError("Expected nonempty [N,192] spatial inputs")
    total = torch.zeros(192, dtype=torch.double, device=device)
    for chunk in x.split(8192):
        total.add_(chunk.to(device=device, dtype=torch.double).sum(0))
    center = total/len(x)
    ss = torch.zeros((), dtype=torch.double, device=device)
    for chunk in x.split(8192):
        ss.add_((chunk.to(device=device, dtype=torch.double)-center).square().sum())
    rms = (ss/x.numel()).sqrt()
    check(bool(torch.isfinite(rms) & (rms>1.e-12)), "Invalid or constant spatial input")
    return center.float(), rms.float()


def create(w: int, device: str) -> rp.RegionDecoder:
    torch.manual_seed(74021+w)
    return rp.RegionDecoder().to(device)


def update(net: rp.RegionDecoder, opt, patches: torch.Tensor, targets: torch.Tensor) -> tuple:
    """One matched batch. Return a digest of the predictions before learning from it."""
    check(patches.shape == (512,192) and targets.shape == (512,392), "Wrong training schedule")
    opt.zero_grad(set_to_none=True)
    output = net(patches)
    signature = digest(output.detach().cpu().numpy())
    loss = F.binary_cross_entropy_with_logits(output,targets,pos_weight=output.new_tensor(3.))
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return signature, float(loss.detach()), float(norm)


def filename(w: int, stage: str, rule: str) -> str:
    return f"decode-{w}-{stage}-{rule}"


def train(w: int, stage: str, rule: str, x: torch.Tensor, normalization: tuple,
          labels: tuple, verify: bool, pilot: bool) -> dict:
    packed, indices = labels
    n = 5 if pilot else STEPS
    check(len(x) == len(packed) and x.dtype == torch.float16 and indices.shape == (n,512),
          "Mismatched feature and label streams")
    net = create(w, fit.DEVICE)
    net.center.copy_(normalization[0])
    net.scale.copy_(normalization[1])
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=DECAY, foreach=False)
    initial = fit.hashes(net)
    trace = []
    for i, ids in enumerate(indices):
        target = torch.from_numpy(teacher.unpack(packed[ids.numpy()])).to(device=fit.DEVICE,dtype=torch.float)
        batch = x[ids].to(device=fit.DEVICE,dtype=torch.float)
        before, loss, norm = update(net,opt,batch,target)
        trace.append(dict(step=i, prediction=before, loss=loss, gradient=norm))
    path = CACHE/(filename(w,stage,rule)+".npz")
    final = fit.hashes(net) if pilot else fit.retain(path,fit.state(net),verify)
    check(all(final[k]!=initial[k] for k in ("first.weight","last.weight"))
          and all(final[k]==initial[k] for k in ("scale","center")), "Unchanged readout or input drift")
    return dict(initial=initial, final=final, trace=trace, samples=digest(indices.numpy()), seed=74021+w,
                weight=w, stage=stage, rule=rule, parameters=sum(p.numel() for p in net.parameters()))


def records(gpu: str) -> dict:
    book = read(OUT/"decoders.json")
    check(book["design"] == design() and book["gpu"] == gpu
          and set(book["fits"]) == {filename(w,s,r) for w in TRAIN for s in rp.STAGES for r in teacher.RULES},
          "Unexpected trained spatial heads")
    return book


def restore(w: int, stage: str, rule: str, book: dict) -> rp.RegionDecoder:
    name = filename(w,stage,rule)
    record = OUT/"decoders"/(name+".json")
    check(sha(record) == book["fits"][name], "Changed decoder fit")
    signature = read(record)["final"]
    net = create(w,fit.DEVICE)
    weights = fit.retrieve(CACHE/(name+".npz"),signature)
    net.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
    check(fit.hashes(net) == signature, "Restored head drift")
    return net.requires_grad_(False).eval()


def run(verify: bool, pilot: bool) -> None:
    gpu = fit.bind()
    y, hidden = sources(gpu)
    report = dict(design=design(), gpu=gpu, fits={})
    targets = {r:supervision(y, r, pilot) for r in teacher.RULES}
    for w in TRAIN:
        indices = {r:(data, rp.sample(vis, w, 5 if pilot else STEPS)) for r,(data,vis) in targets.items()}
        before, schedules = None, {}
        for stage in rp.STAGES:
            x = features(hidden,w,stage,pilot)
            stats = normalization(x, fit.DEVICE)
            for rule in teacher.RULES:
                name = filename(w,stage,rule)
                row = train(w,stage,rule,x,stats,indices[rule],verify,pilot)
                weights = {k:v for k,v in row["initial"].items() if k not in ("center","scale")}
                before = weights if before is None else before
                check(weights == before and schedules.setdefault(rule,row["samples"]) == row["samples"],
                      "Different initialization or sampling stream")
                if not pilot:
                    path = OUT/"decoders"/(name+".json")
                    clips.save(path,row,verify)
                    report["fits"][name] = sha(path)
                print("Checked patch fit", name, flush=True)
            del x
            gc.collect()
        if pilot:
            print("Verified patch fit pilot", w)
            return
    check(len(report["fits"]) == 18 and report["design"] == design(), "Changed or missing model")
    clips.save(OUT/"decoders.json",report,verify)
    print("Verified matched mask decoders", len(report["fits"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    run(args.verify,args.pilot)
