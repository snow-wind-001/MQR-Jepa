"""Train zero-initialized residual observers on sealed self-rollouts of LeWM."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_window_cache as source
from mqr.jepa import window_residual as wm

archive, seal, fit = source.archive, source.seal, source.fit
BATCH, STEPS = 128, 4096
MODES = wm.ARMS + wm.INTERVENTIONS


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=fit.SEEDS, required=True)
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.pilot < 0 or (args.pilot and args.seed):
        parser.error("Use seed zero for a positive wiring test")
    return args


def paths(seed: int, pilot: int) -> tuple[Path, Path]:
    folder, cache = source.paths(pilot, "residual")
    return folder/str(seed), cache/str(seed)


def schedule(seed: int, count: int, pilot: int) -> tuple[np.ndarray, np.ndarray]:
    if count < 1 or seed not in fit.SEEDS:
        raise ValueError("Invalid support or training seed")
    steps = 12 if pilot else STEPS
    rng = np.random.default_rng(958218 + seed)
    rows = rng.integers(count, size=(steps, BATCH))
    warm = max(2, int(np.ceil(.05*steps)))
    lr = np.r_[np.linspace(.01, 1., warm),
               .51+.49*np.cos(np.pi*np.arange(1, steps-warm+1)/(steps-warm))]
    return rows, (.0005*lr).astype(np.float32)


def inputs(seed: int, pilot: int, gpu: str) -> tuple:
    parent = 1 if pilot else 0
    folder, cache = source.paths(parent)
    cfg, x, rows = source.table(parent, gpu)
    report = signed(folder/"audit.json")
    manifest = signed(folder/"submitted.json")
    check(cfg == read(folder/"design.json") and report["source"] == sha(folder/"submitted.json")
          and manifest["design"] == sha(folder/"design.json")
          and manifest["items"][str(seed)] == sha(folder/f"{seed}.json"), "Unverified training cache")
    entry = signed(folder/f"{seed}.json")
    arrays = archive.retrieve(cache/f"{seed}.npz", entry["arrays"])
    anchors, action = source.context(x, rows[:, 1])
    trajectory = wm.Trajectory(anchors.cuda(), action.cuda(), torch.from_numpy(arrays["prior"]).cuda())
    target = torch.from_numpy(x["z"][rows[:, 1:]+np.arange(10, 56, 5)]).cuda()
    check(trajectory.priors.shape == (len(rows), 11, 192)
          and target.shape == (len(rows), 10, 192) and cfg["train"]+cfg["check"] == len(rows),
          "Unaligned rollout labels")
    files = (Path(__file__), Path(wm.__file__), Path(source.__file__),
             ROOT/"mqr/jepa/erasure_memory.py", ROOT/"analysis/mqr_jepa_window_residual.py",
             ROOT/"analysis/mqr_jepa_window_residual_protocol.md", ROOT/"test_mqr_jepa_window_residual.py")
    seq = schedule(seed, cfg["train"], pilot)
    meta = dict(seed=seed, pilot=pilot, gpu=gpu, models=list(wm.ARMS), modes=list(MODES),
                batch=BATCH, steps=len(seq[0]), training=cfg["train"], validation=cfg["check"],
                parents=dict(model=sha(folder/f"{seed}.json"), review=sha(folder/"audit.json")),
                plan=[digest(s) for s in seq], origin=cfg["schedule"],
                code={str(f.relative_to(ROOT)):sha(f) for f in files})
    return trajectory, target, meta, seq


def train(name: str, seed: int, data: wm.Trajectory, target: torch.Tensor,
          seq: tuple) -> tuple:
    """Capture updates only after Adam state has been initialized in eager mode."""
    torch.manual_seed(530931 + seed)
    net = wm.Corrector(name).cuda()
    order, rates = (torch.from_numpy(a).cuda() for a in seq)
    idx, lr = order[0].clone(), rates[0].clone()
    params = list(net.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=.001, fused=True, capturable=True)
    trace = target.new_empty((len(order), 3))
    check(order.min().item() >= 0 and order.max().item() < len(target)
          and len(target) == len(data.anchors), "Label outside the fit stream")

    def update():
        opt.zero_grad(set_to_none=True)
        y = net(data.take(idx))
        loss, terms = wm.objective(y, target[idx])
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        return torch.cat((terms, g[None]))

    stream, graph = torch.cuda.Stream(), torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for t in range(len(order)):
            idx.copy_(order[t])
            lr.copy_(rates[t])
            if t < 3:
                trace[t].copy_(update())
            else:
                if t == 3:
                    with torch.cuda.graph(graph, stream=stream):
                        saved = update()
                graph.replay()
                trace[t].copy_(saved)
    torch.cuda.current_stream().wait_stream(stream)
    history = trace.cpu().numpy()
    check(len(opt.state) == len(params) and
          {int(m["step"].item()) for m in opt.state.values()} == {len(order)}
          and np.isfinite(history).all() and all(torch.isfinite(v).all() for v in params),
          "Optimizer or numerical error")
    return net.eval().requires_grad_(False), history


def restore(seed: int, pilot: int, name: str):
    folder, cache = paths(seed, pilot)
    cfg = read(folder/"design.json")
    result = signed(folder/(name+".json"))
    check(all(sha(ROOT/f) == v for f, v in cfg["code"].items()) and cfg["seed"] == seed
          and cfg["pilot"] == pilot and name in wm.ARMS and result["name"] == name
          and sha(folder/"design.json") == result["design"], "Residual checkpoint changed")
    net = wm.Corrector(name).cuda()
    weights = archive.retrieve(cache/(name+".npz"), result["weights"])
    net.load_state_dict({k:torch.from_numpy(v) for k, v in weights.items()})
    return net.eval().requires_grad_(False)


@torch.no_grad()
def predict(net: wm.Corrector, inputs: wm.Trajectory) -> dict:
    out = {net.name: net(inputs).cpu().numpy()}
    if net.name == "ring":
        out.update({k: net(inputs, k).cpu().numpy() for k in wm.INTERVENTIONS})
        check(np.array_equal(out["base"], inputs.priors[:, 1:].cpu().numpy()),
              "Zero intervention is not exact")
    return out


def main() -> None:
    args = options()
    gpu = source.data.setup()
    torch.cuda.set_per_process_memory_fraction(.32, 0)
    folder, cache = paths(args.seed, args.pilot)
    data, target, design, seq = inputs(args.seed, args.pilot, gpu)
    seal(folder/"design.json", design, False)
    stamp = sha(folder/"design.json")
    cut = design["training"]
    support = data.take(slice(cut))
    items = {}
    for name in wm.ARMS:
        file = folder/(name+".json")
        ready = file.with_suffix(".verified.json") if args.verify else file
        if args.resume and ready.exists():
            row = signed(file) if args.verify else read(file)
            check(row["design"] == stamp, "Changed training specification")
        else:
            start = perf_counter()
            model, trace = train(name, args.seed, support, target[:cut], seq)
            weights = archive.retain(cache/(name+".npz"), fit.arrays(model), args.verify)
            loss = archive.retain(cache/(name+"-loss.npz"), dict(trace=trace), args.verify)
            forecast = archive.retain(cache/(name+"-check.npz"), predict(model, data.take(slice(cut, None))),
                                      args.verify)
            seal(file, dict(name=name, design=stamp, parameters=fit.parameters(model), weights=weights,
                            history=loss, outputs=forecast), args.verify)
            print("Submitted residual observer", args.seed, name, len(trace),
                  round(perf_counter()-start, 1), "s", flush=True)
            del model
        items[name] = sha(file)
    check(all(sha(ROOT/f) == v for f,v in design["code"].items()), "Dependency changed during fit")
    seal(folder/"submitted.json", dict(design=stamp, items=items), args.verify)


if __name__ == "__main__":
    main()
