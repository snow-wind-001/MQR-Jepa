"""Fine-tune the public three-frame LeWM predictor as a matched comparison."""
from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_erasure_training as fit
from mqr.jepa import erasure_window as short

data = fit.data
OUT, CACHE = data.OUT/"window", data.CACHE/"window"


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=fit.SEEDS, required=True)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.pilot < 0:
        p.error("A wiring trial needs a positive number")
    return args


def folders(seed: int, pilot: int) -> tuple[Path, Path]:
    if pilot:
        root = CACHE/f"pilot{pilot}"/str(seed)
        return root, root/"arrays"
    return OUT/str(seed), CACHE/str(seed)


def schedule(lengths: np.ndarray, seed: int, pilot: int) -> tuple:
    """Use exactly the same sampled clips and masks as the other observers."""
    seq = fit.schedule(lengths, seed, pilot)
    starts, visible = (np.vstack([v[i] for v in seq]) for i in (0, 1))
    step = np.arange(len(starts))
    warm = int(np.ceil(.05*len(step)))
    epoch = step // (len(step)//5)
    lr = .00005 * (.1 + .45 * (1. + np.cos(np.pi*epoch/4.)))
    lr[:warm] = np.linspace(.0000005, .00005, warm)
    return starts, visible, lr.astype(np.float32)


def design(args, gpu: str, spec: dict, seq: tuple) -> dict:
    src = data.folders("pilot", 3)[0] if args.pilot else data.folders("fit")[0]
    paths = [Path(__file__), ROOT/"analysis/mqr_jepa_erasure_window.py",
             ROOT/"analysis/mqr_jepa_erasure_window_protocol.md", ROOT/"mqr/jepa/erasure_window.py",
             ROOT/"experiments/mqr_jepa_erasure_training.py", ROOT/"test_mqr_jepa_erasure_window.py",
             ROOT/"UsedCode/JEPA/le-wm/train.py"]
    libs = ("stable_worldmodel.wm.lewm.module", "stable_worldmodel.wm.lewm.lewm")
    return dict(seed=args.seed, pilot=args.pilot, gpu=gpu, source=spec["source"],
                audit=sha(src/"audit.json"), parent=sha(src/"submitted.json"),
                code={str(p.relative_to(ROOT)):sha(p) for p in paths},
                libs={lib:sha(Path(import_module(lib).__file__)) for lib in libs},
                batch=fit.BATCH, count=len(seq[0]), clips=digest(seq[0]),
                visible=digest(seq[1]), lr=digest(seq[2]), torch=str(torch.__version__))


def restore(seed: int, pilot: int = 0):
    folder, cache = folders(seed, pilot)
    spec, result = read(folder/"design.json"), signed(folder/"submitted.json")
    check(spec["seed"] == seed and spec["pilot"] == pilot and result["design"] == sha(folder/"design.json")
          and all(sha(ROOT/k)==v for k,v in spec["code"].items())
          and all(sha(Path(import_module(lib).__file__))==v for lib,v in spec["libs"].items()),
          "Changed window training")
    model = data.model()
    part = short.components(model)
    weights = fit.archive.retrieve(cache/"window.npz", result["weights"])
    part.load_state_dict({k:torch.from_numpy(x) for k,x in weights.items()}, strict=True)
    check(fit.labels(fit.arrays(part)) == result["weights"], "Different window weights")
    return model.requires_grad_(False).eval()


def train(seed: int, a: dict, seq: tuple) -> tuple:
    """Optimizer graph with dropout, starting after three counted warm-up updates."""
    model = data.model()
    visual = torch.nn.ModuleList([model.encoder, model.projector])
    frozen = fit.labels(fit.arrays(visual))
    part = short.components(model).requires_grad_(True).train()
    check(not visual[0].training and not visual[1].training, "Unfrozen encoder")
    torch.manual_seed(seed)
    params = list(part.parameters())
    device = "cuda:0"
    z, actions, empty = [torch.from_numpy(a[k]).to(device) for k in ("z", "actions", "hidden")]
    idx, visibility, rate = [torch.from_numpy(x).to(device) for x in seq]
    starts, full, lr = idx[0].clone(), visibility[0].clone(), rate[0].clone()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=.001, capturable=True, fused=True)
    skip, time = torch.arange(0,51,5,device=device), torch.arange(50,device=device)
    trace = torch.empty((len(idx), 2), device=device)

    def update():
        opt.zero_grad(set_to_none=True)
        images = z[starts[:, None]+skip]
        u = actions[starts[:, None]+time].reshape(fit.BATCH, 10, 5, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss = short.objective(model, images, u, full, empty)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        return torch.stack((loss.detach(), norm))

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    start = perf_counter()
    with torch.cuda.stream(stream):
        for k in range(len(idx)):
            starts.copy_(idx[k])
            full.copy_(visibility[k])
            lr.copy_(rate[k])
            if k < 3:
                trace[k].copy_(update())
            else:
                if k == 3:
                    with torch.cuda.graph(graph, stream=stream):
                        measured = update()
                graph.replay()
                trace[k].copy_(measured)
            if k > 0 and k%1000 == 0:
                stream.synchronize()
                print("Trained", k, round(perf_counter()-start, 1), "s", flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    losses = trace.cpu().numpy()
    elapsed = perf_counter()-start
    check(len(opt.state)==len(params) and {int(p["step"].item()) for p in opt.state.values()}=={len(idx)}
          and np.isfinite(losses).all() and frozen==fit.labels(fit.arrays(visual)),
          "Incorrect optimizer steps or encoder drift")
    saved = fit.arrays(part)
    check(all(np.isfinite(x).all() for x in saved.values()), "Nonfinite predictor")
    print("Trained", len(idx), round(elapsed, 2), "s", torch.cuda.max_memory_allocated(), "B", flush=True)
    return saved, losses, fit.parameters(part), frozen


def main() -> None:
    args = options()
    gpu = data.setup()
    torch.cuda.set_per_process_memory_fraction(.42, 0)
    spec, a = fit.source("pilot" if args.pilot else "fit", gpu)
    seq = schedule(a["lengths"], args.seed, args.pilot)
    cfg = design(args, gpu, spec, seq)
    folder, cache = folders(args.seed, args.pilot)
    fit.seal(folder/"design.json", cfg, False)
    values, trace, n, frozen = train(args.seed, a, seq)
    saved = fit.archive.retain(cache/"window.npz", values, args.verify)
    losses = fit.archive.retain(cache/"loss.npz", {"trace":trace}, args.verify)
    check(cfg==design(args, gpu, spec, seq), "Window registration changed")
    fit.seal(folder/"submitted.json", dict(design=sha(folder/"design.json"), parameters=n, visual=frozen,
             weights=saved, trace=losses), args.verify)
    print("Submitted window training", args.seed, len(trace), flush=True)


if __name__=="__main__":
    main()
