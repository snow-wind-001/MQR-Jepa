"""Learn residual command states from frozen visual targets, then recondition LeWM."""
from __future__ import annotations

from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_visual_port_data as data
from mqr.jepa import visual_port as vp

seal, archive = data.seal, data.archive
DEVICE = "cuda:0"
NEAR = (1, 3, 5)
PANEL = ("ring", *vp.INTERVENTIONS)


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        folder = data.native.CACHE/"port"/f"trial{pilot}"
        return folder, folder/"arrays"
    return data.native.OUT/"port", data.native.CACHE/"port"


class Dataset:
    """Verify each parent recording before loading the requested split."""

    def __init__(self, pilot: int, gpu: str) -> None:
        self.root, self.cache = data.paths(int(bool(pilot)))
        self.spec = read(self.root/"design.json")
        self.receipt = signed(self.root/"submitted.json")
        self.audit = signed(self.root/"audit.json")
        self.identity = sha(self.root/"audit.json")
        ref = data.native.OUT/"public/design.json"
        common = read(ref)["common"]
        check(self.audit["submitted"] == sha(self.root/"submitted.json")
              and self.receipt["design"] == sha(self.root/"design.json")
              and self.spec["source"] == sha(ref) and self.spec["gpu"] == gpu
              and all(sha(ROOT/k) == v for k, v in self.spec["files"].items())
              and data.native.release() == common["release"]
              and all(sha(Path(import_module(k).__file__)) == v for k, v in common["libs"].items()),
              "Mismatched input, release or runtime")
        self.scale = np.asarray(self.spec["scale"])
        # Independently include all 603 original planner sources and three repeat pilots.
        sources = set()
        for part in ("dev", "public", "pilot"):
            f = data.native.CACHE/"trial1" if part == "pilot" else data.native.OUT/part
            sources.update(e for _, e, _ in read(f/"design.json")["selection"])
        for p in (0, 1):
            f, _ = data.previous.paths(p)
            for g in read(f/"design.json")["batches"]:
                sources.update(e for _, e, _ in g["selection"])
        check(len(sources) == 606, "Duplicate evaluation origins")
        for p in data.PARTS:
            episodes = [e for e, t in self.spec["layout"][p]]
            check(len(episodes) == self.audit["counts"][p] == len(set(episodes))
                  and not sources.intersection(episodes), "Training/evaluation overlap")
            sources.update(episodes)

    def load(self, split: str) -> dict:
        if split not in data.PARTS:
            raise ValueError("Unknown sample split")
        pieces = []
        for name, rows in data.chunks(self.spec):
            if not name.startswith(split+"-"):
                continue
            reference = self.root/"receipts"/(name+".json")
            audit = self.root/"checks"/(name+".json")
            row = signed(reference)
            check(self.audit["checks"][name] == sha(audit) and row["design"] == self.receipt["design"]
                  and signed(audit) == dict(n=len(rows), parent=sha(reference))
                  and self.receipt["clips"][name] == sha(reference), "Changed verified observations")
            pieces.append(archive.retrieve(self.cache/(name+".npz"), row["arrays"]))
        return {k: np.concatenate([p[k] for p in pieces]) for k in ("commands", "codes", "predictions")}


def design(pilot: int, gpu: str, source: Dataset) -> dict:
    files = [Path(__file__), Path(data.__file__), Path(vp.__file__), Path(vp.time.__file__),
             ROOT/"mqr/jepa/orthogonal_innovation.py", ROOT/"analysis/mqr_jepa_visual_port.py",
             ROOT/"analysis/mqr_jepa_visual_port_protocol.md", ROOT/"test_mqr_jepa_visual_port.py"]
    return dict(pilot=pilot, gpu=gpu, data=source.identity, variants=list(vp.VARIANTS),
                interventions=list(vp.INTERVENTIONS), seeds=[0] if pilot else [0, 1, 2],
                steps=4 if pilot else 1024, codes={str(k.relative_to(ROOT)): sha(k) for k in files})


def observed(batch: dict, offset: int, device: str = DEVICE) -> vp.History:
    """Copy exactly two camera codes, one predicted path and 25 prior commands."""
    if offset not in range(5):
        raise ValueError("Need 25 earlier and at least 5 later commands")
    j = 5*offset
    items = (batch["codes"][:, j], batch["codes"][:, j+25],
             batch["predictions"][:, offset], batch["commands"][:, j:j+25])
    return vp.History(*(torch.tensor(a, device=device, dtype=torch.float32) for a in items))


def training(batch: dict, device: str = DEVICE) -> tuple:
    x = [vp.features(observed(batch, j, device)) for j in range(5)]
    paired = vp.Features(*(torch.cat(xs) for xs in zip(*x, strict=True)))
    u = np.concatenate([batch["commands"][:, j:j+5] for j in range(25, 50, 5)])
    labels = np.concatenate([batch["codes"][:, j+np.asarray(NEAR)] for j in range(25, 50, 5)])
    return paired, torch.tensor(u, device=device, dtype=torch.float32), torch.tensor(labels, device=device)


def create(kind: str, seed: int, x: vp.Features, y: torch.Tensor) -> vp.Observer:
    torch.manual_seed(289013+seed)
    net = vp.Observer(kind).to(y.device)
    center = x.measured.double().mean(0)
    rms = (x.measured.double()-center).square().mean().sqrt()
    std = (y.double()-x.measured[:, None].double()).square().mean((0, 2)).sqrt()
    check(float(rms) > 0 and bool((std > 0).all()), "Degenerate calibration")
    net.center.copy_(center)
    net.rms.copy_(rms)
    net.change_scale.copy_(std)
    return net


def schedule(n: int, seed: int, steps: int) -> np.ndarray:
    return np.random.default_rng(271791+seed).integers(n, size=(steps, 256))


def train(net: vp.Observer, x: vp.Features, u: torch.Tensor, y: torch.Tensor, ids: np.ndarray) -> np.ndarray:
    """CUDA graph with exactly len(ids) updates, no trainable parameters in the released model."""
    order = torch.as_tensor(ids, device=y.device)
    batch = order[0].clone()
    params = list(net.parameters())
    opt = torch.optim.AdamW(params, lr=.002, weight_decay=.001, fused=True, capturable=True)
    log = y.new_empty(len(order), 4)

    def update():
        opt.zero_grad(set_to_none=True)
        _, prediction = net(x.select(batch), u[batch])
        terms = ((prediction-y[batch])/net.change_scale[None, :, None]).square().mean((0, 2))
        terms.mean().backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        return torch.cat((terms.detach(), norm[None]))

    stream, graph = torch.cuda.Stream(), torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for j, chunk in enumerate(order):
            batch.copy_(chunk)
            if j < 3:
                log[j].copy_(update())
            else:
                if j == 3:
                    with torch.cuda.graph(graph, stream=stream):
                        metrics = update()
                graph.replay()
                log[j].copy_(metrics)
    torch.cuda.current_stream().wait_stream(stream)
    result = log.cpu().numpy()
    check(set(int(d["step"].item()) for d in opt.state.values()) == {len(order)}
          and len(opt.state) == len(params) and np.isfinite(result).all(), "Training trace incomplete")
    return result


def conditions(x: dict, scale: np.ndarray, residual: torch.Tensor) -> torch.Tensor:
    """Use the future recorded actions only after freezing the per-episode estimate."""
    u = torch.tensor(x["commands"][:, 25:].copy(), dtype=torch.float64, device=residual.device)
    step = vp.offset(residual.double())
    unit = torch.as_tensor(scale, device=u.device, dtype=u.dtype)
    u[:, :5] += step[:, None]
    return ((u-unit[0])/unit[1]).float().reshape(len(u), 1, 5, 10)


def rollout(net, measured: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Frozen LeWM, one image and one plan per recording."""
    features = measured[:, None, None]
    info = dict(pixels=measured.new_zeros(len(q), 1, 1, 1), emb=features)
    return net.rollout(info, q)["predicted_emb"][:, 0, 1:]


@torch.inference_mode()
def evaluate(model, net: vp.Observer, dev: dict, mode: str, scale: np.ndarray) -> dict:
    history = observed(dev, 0)
    x = vp.features(history, mode)
    state = net.estimate(x, mode)
    q = conditions(dev, scale, state.residual)
    y = torch.as_tensor(dev["commands"][:, 25:30].copy(), device=DEVICE, dtype=torch.float32)
    short = net.predict(x, state, y)
    long = torch.cat([rollout(model, z, u) for z, u in zip(x.measured.split(128), q.split(128), strict=True)])
    values = dict(beta=x.beta, residual=state.residual, path=state.path, current=state.current, near=short, far=long)
    out = {k: v.cpu().numpy() for k, v in values.items()}
    check(all(np.isfinite(v).all() for v in out.values()), "Nonfinite response")
    return out


def main() -> None:
    from stable_worldmodel.wm.utils import load_pretrained
    args, gpu = data.previous.options(), data.visual.setup()
    root, cache = paths(args.pilot)
    source = Dataset(args.pilot, gpu)
    cfg = design(args.pilot, gpu, source)
    seal(root/"design.json", cfg, False)
    fingerprint = sha(root/"design.json")
    model = load_pretrained(str(data.native.WEIGHTS/"weights.pt")).eval().requires_grad_(False).cuda()
    check(source.receipt["model"] == archive.hashes(model), "Wrong base model")
    x, u, y = training(source.load("fit"))
    dev = source.load("dev")
    items = {}
    for seed in cfg["seeds"]:
        ids = schedule(len(u), seed, cfg["steps"])
        for kind in vp.VARIANTS:
            name = f"{seed}-{kind}"
            file = root/"fits"/(name+".json")
            ready = file.with_suffix(".verified.json") if args.verify else file
            if not (args.resume and ready.exists()):
                net = create(kind, seed, x, y)
                initial = archive.hashes(net)
                trace = train(net, x, u, y, ids)
                net.eval()
                fit = archive.retain(cache/(name+".npz"), dict(trace=trace, **archive.state(net)), args.verify)
                predictions = {}
                for mode in PANEL if kind == "ring" else ("ring",):
                    out = evaluate(model, net, dev, mode, source.scale)
                    predictions[mode] = archive.retain(cache/(name+"-"+mode+".npz"), out, args.verify)
                seal(file, dict(design=fingerprint, key=name, initial=initial, schedule=digest(ids),
                               parameters=sum(p.numel() for p in net.parameters()), fit=fit, results=predictions),
                     args.verify)
                del net
                print("Submitted Reacher predictions", name, flush=True)
            result = signed(file) if args.verify else read(file)
            check(result["design"] == fingerprint and result["key"] == name, "Stale fit")
            items[name] = sha(file)
    check(archive.hashes(model) == source.receipt["model"], "Changed LeWM parameters")
    seal(root/"submitted.json", dict(design=fingerprint, items=items), args.verify)


if __name__ == "__main__":
    main()
