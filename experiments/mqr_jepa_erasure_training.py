"""Paired training on self-supervised motion in signed LeWM videos only."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_erasure_data as data
from mqr.jepa import erasure_memory as mem

OUT, CACHE = data.OUT / "memory", data.CACHE / "memory"
SEEDS = (0, 1, 2)
PHASES = ("chart",) + mem.ARMS
BATCH, STEPS = 128, (5218, 7827)
archive, seal = data.room.archive, data.seal


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--phase", choices=PHASES+("transport",), default="chart")
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.pilot < 0:
        p.error("Use a separate positive identifier for each short trial")
    return args


def folders(seed: int, pilot: int) -> tuple[Path, Path]:
    if pilot:
        root = CACHE / f"pilot{pilot}" / str(seed)
        return root, root / "arrays"
    return OUT / str(seed), CACHE / str(seed)


def parent(split: str, gpu: str) -> tuple[dict, dict, Path]:
    """Training never obtains evaluation arrays. The confirm path requires its own lock."""
    check(split in ("pilot", "fit", "dev", "confirm"), "Unknown video partition")
    folder, cache = data.folders(split, 3 if split == "pilot" else 0)
    spec = read(folder / "design.json")
    submit = signed(folder / "submitted.json")
    audit = signed(folder / "audit.json")
    check(spec["split"] == split and spec["gpu"] == gpu and
          spec["source"]["protocol"] == sha(ROOT / "analysis/mqr_jepa_erasure_data_protocol.md")
          and spec["release"] == data.release()
          and all(sha(ROOT / k) == v for k, v in spec["code"].items())
          and submit["design"] == sha(folder / "design.json") and
          audit["inputs"] == sha(folder / "submitted.json") and
          audit["hidden"] == submit["hidden"] and
          len(spec["origins"]) == spec["source"]["sizes"][split]
          and (split == "fit" or len(audit["batches"]) == len(submit["batches"])),
          "Stale or unchecked encoder parent")
    if split == "confirm":
        plan = signed(data.OUT / "planning.json")
        check(plan["partition"] == spec["source"] and plan["split"] == "confirm" and
              plan["qualified"], "Unapproved confirmation")
    return spec, submit, cache


def source(split: str, gpu: str) -> tuple[dict, dict]:
    spec, submit, cache = parent(split, gpu)
    a = archive.retrieve(cache / "inputs.npz", submit["arrays"])
    check(digest(a["lengths"]) == spec["lengths"] and sum(a["lengths"]) == len(a["z"])
          and len(a["actions"]) == len(a["z"]), "Invalid sequence boundaries")
    return spec, a


def schedule(lengths: np.ndarray, seed: int, pilot: int) -> tuple:
    """Start, view schedule and learning rates for both stages, independent of model."""
    check(lengths.ndim == 1 and (lengths >= 51).all() and seed in SEEDS, "No valid clips")
    starts = np.concatenate([np.arange(i - n, i - 50, dtype=np.int64)
                             for i, n in zip(lengths.cumsum(), lengths, strict=True)])
    counts = (60, 90) if pilot else STEPS
    rng = np.random.default_rng(904718 + seed)
    indices = rng.choice(starts, (sum(counts), BATCH))
    full = rng.random(indices.shape) < .5
    groups = []
    offset = 0
    for size in counts:
        warm = math.ceil(.05 * size)
        rate = .0003 * np.r_[np.linspace(.01, 1., warm),
                              .01 + .495*(1. + np.cos(np.pi * np.arange(1, size-warm+1)/(size-warm)))]
        s = slice(offset, offset + size)
        groups.append((indices[s], full[s], rate.astype(np.float32)))
        offset += size
    return tuple(groups)


def create(phase: str, seed: int) -> torch.nn.Module:
    """Identical readout and decoder initializations across all arms of one seed."""
    check(phase in PHASES and seed in SEEDS, "Unregistered network")
    torch.manual_seed(seed + (0 if phase == "chart" else 80739))
    return (mem.Coordinates() if phase == "chart" else mem.Observer(phase)).to("cuda:0")


def arrays(model: torch.nn.Module) -> dict:
    return {k: p.detach().cpu().numpy().copy() for k, p in model.state_dict().items()}


def parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def labels(values: dict) -> dict:
    return {k: digest(v) for k, v in values.items()}


def design(seed: int, pilot: int, gpu: str, parent_spec: dict, seq: tuple) -> dict:
    split = "pilot" if pilot else "fit"
    folder, _ = data.folders(split, 3 if pilot else 0)
    paths = [Path(__file__), ROOT / "mqr/jepa/erasure_memory.py",
             ROOT / "analysis/mqr_jepa_erasure_training_protocol.md",
             ROOT / "analysis/mqr_jepa_erasure_training.py",
             ROOT / "test_mqr_jepa_erasure_memory.py"]
    return dict(seed=seed, pilot=pilot, gpu=gpu, torch=str(torch.__version__),
                partition=parent_spec["source"], train_split=split,
                audit=sha(folder / "audit.json"), inputs=sha(folder / "submitted.json"),
                code={str(p.relative_to(ROOT)): sha(p) for p in paths},
                sequence=[dict(starts=digest(i), visible=digest(f), lr=digest(r), count=len(r))
                          for i, f, r in seq], batch=BATCH, names=list(PHASES))


def restore(phase: str, seed: int, pilot: int = 0) -> torch.nn.Module:
    folder, cache = folders(seed, pilot)
    spec = read(folder / "design.json")
    record = signed(folder / f"{phase}.json")
    check(spec["seed"] == seed and spec["pilot"] == pilot and record["phase"] == phase
          and record["design"] == sha(folder / "design.json") and
          all(sha(ROOT / k) == v for k, v in spec["code"].items())
          and (phase == "chart" or record["chart"] == sha(folder / "chart.json")),
          "Model design changed")
    net = create(phase, seed)
    weights = archive.retrieve(cache / f"{phase}.npz", record["weights"])
    net.load_state_dict({k: torch.from_numpy(x) for k, x in weights.items()}, strict=True)
    check(labels(arrays(net)) == record["weights"] and parameters(net) == record["parameters"],
          "Incorrect network restoration")
    return net.requires_grad_(False).eval()


@dataclass
class Bank:
    z: torch.Tensor
    physical: torch.Tensor
    coord: torch.Tensor | None = None

    @classmethod
    def load(cls, a: dict, spec: dict) -> "Bank":
        z = torch.from_numpy(a["z"]).to("cuda:0")
        scale = z.new_tensor(spec["scale"])
        u = torch.from_numpy(a["actions"]).to(z.device)
        return cls(z, (u * scale[1] + scale[0]).clamp(-1., 1.))

    @torch.no_grad()
    def encode(self, chart: mem.Coordinates) -> None:
        self.coord = torch.cat([chart(x) for x in self.z.split(16384)])


def optimize(net: torch.nn.Module, table: Bank, seq: tuple, phase: str) -> np.ndarray:
    """Capture a deterministic step after three real warm-up updates, with no extra update."""
    timing = perf_counter()
    device = table.z.device
    idx, visible, rates = [torch.from_numpy(x).to(device) for x in seq]
    lr = rates[0].clone()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.001, capturable=True, fused=True)
    starts = idx[0].clone()
    full = visible[0].clone()
    offsets = torch.arange(50, device=device)
    stride = torch.arange(0, 51, 5, device=device)
    initial = (stride < 10)[None]
    log = torch.empty((len(idx), 4), device=device)
    params = list(net.parameters())

    def update() -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        frames = starts[:, None] + stride[None]
        z = table.z[frames]
        u = table.physical[starts[:, None] + offsets[None]].view(BATCH, 10, 5, 2)
        if phase == "chart":
            loss = mem.motion_loss(net(z), u)
            metrics = loss.detach().expand(3)
        else:
            seen = (initial | full[:, None]).unsqueeze(-1)
            loss, metrics = net.objective(table.coord[frames], seen, u, z)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        return torch.cat((metrics, norm[None]))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for i in range(len(idx)):
            starts.copy_(idx[i])
            full.copy_(visible[i])
            lr.copy_(rates[i])
            if i < 3:
                log[i].copy_(update())
            else:
                if i == 3:
                    with torch.cuda.graph(graph, stream=stream):
                        result = update()
                graph.replay()
                log[i].copy_(result)
            if i > 0 and i % 2000 == 0:
                stream.synchronize()
                print("Progress", phase, i, round(perf_counter() - timing, 1), flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    values = log.cpu().numpy()
    steps = [int(s["step"].item()) for s in opt.state.values()]
    check(len(steps) == len(params) and set(steps) == {len(idx)} and np.isfinite(values).all(),
          "Missing or unstable optimizer update")
    return values


def main() -> None:
    args = options()
    gpu = data.setup()
    split = "pilot" if args.pilot else "fit"
    parent_spec, a = source(split, gpu)
    bank = Bank.load(a, parent_spec)
    seq = schedule(a["lengths"], args.seed, args.pilot)
    folder, cache = folders(args.seed, args.pilot)
    design_file = folder / "design.json"
    cfg = design(args.seed, args.pilot, gpu, parent_spec, seq)
    seal(design_file, cfg, False)
    for phase in (mem.ARMS if args.phase == "transport" else (args.phase,)):
        ref = None
        if phase != "chart":
            ref = sha(folder / "chart.json")
            if bank.coord is None:
                bank.encode(restore("chart", args.seed, args.pilot))
        net = create(phase, args.seed)
        t = perf_counter()
        init = labels(arrays(net))
        trace = optimize(net, bank, seq[int(phase != "chart")], phase)
        timed = perf_counter() - t
        weights = arrays(net)
        check(all(np.isfinite(x).all() for x in weights.values()), "Parameters diverged")
        stats = archive.retain(cache / f"{phase}-loss.npz", {"trace": trace}, args.verify)
        final = archive.retain(cache / f"{phase}.npz", weights, args.verify)
        item = dict(phase=phase, chart=ref, design=sha(design_file), init=init,
                    parameters=parameters(net), trace=stats, steps=len(trace), weights=final)
        check(cfg == design(args.seed, args.pilot, gpu, parent_spec, seq), "Design changed")
        seal(folder / f"{phase}.json", item, args.verify)
        print("Submitted", phase, args.seed, len(trace), round(timed, 2), "s", flush=True)
        del net
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
