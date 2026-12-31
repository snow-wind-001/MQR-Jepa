"""Train and submit causal scene-separated motion models. No simulation states."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_scene_content as sensor
from mqr.jepa import scene_motion as sm

data, archive, seal = sensor.data, sensor.archive, sensor.seal
FIELDS = ("measured", "physical", "z", "prediction")


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        trial = data.base.CACHE/"scene_motion"/f"trial{pilot}"
        return trial, trial/"arrays"
    return data.base.OUT/"scene_motion", data.base.CACHE/"scene_motion"


def source(pilot: int, gpu: str) -> tuple:
    book = sensor.Clips(pilot)
    base, cache = sensor.paths(int(bool(pilot)))
    status, receipt = signed(base/"audit.json"), signed(base/"submitted.json")
    check(status["submitted"] == sha(base/"submitted.json")
          and receipt["design"] == sha(base/"design.json")
          and read(base/"design.json") == sensor.design(int(bool(pilot)), gpu, book), "Unverified spatial inputs")
    files = [Path(__file__), Path(sm.__file__), Path(sensor.__file__), Path(sm.od.__file__), Path(sm.sr.__file__),
             ROOT/"mqr/jepa/patch_motion.py", ROOT/"mqr/jepa/zero_fusion.py", ROOT/"test_mqr_jepa_scene_motion.py",
             ROOT/"analysis/mqr_jepa_scene_motion_protocol.md", ROOT/"analysis/mqr_jepa_scene_motion.py",
             ROOT/"analysis/mqr_jepa_state_reference.py", ROOT/"analysis/mqr_jepa_object_reference.py",
             ROOT/"analysis/mqr_jepa_observer_reference.py"]
    design = dict(pilot=pilot, gpu=gpu, reader=sha(base/"audit.json"), data=book.identity,
                  files={str(k.relative_to(ROOT)): sha(k) for k in files},
                  variants=sm.VARIANTS, interventions=list(sm.ABLATIONS), online=list(sm.ONLINE),
                  seeds=[0] if pilot else [0, 1, 2], steps=4 if pilot else 1024,
                  lr=.002, deployable=bool(status["passed"]))
    return design, book, cache, receipt


def first_sensor(cache: Path, metadata: dict, part: str) -> torch.Tensor:
    """Copy only the deployed t0 pose estimate, never the next image in the archive."""
    arrays = archive.retrieve(cache/(part+".npz"), metadata["arrays"][part])
    pose, valid = (torch.from_numpy(arrays["late_"+name][::2].copy()) for name in ("values", "valid"))
    return sm.as_image(pose, valid)


def inputs(batch: dict, motion: sm.Motion, offset: int, first: torch.Tensor | None = None) -> sm.Inputs:
    """Slice exactly one start; never pass all five overlapping windows into the network."""
    if not 0 <= offset < 5 or (first is not None and offset):
        raise ValueError("Deployed image reader is available only for the first frame")
    j = 5*offset
    initial = batch["measured"][:, offset].clone() if first is None else first
    actions = batch["physical"][:, j:j+25].double()
    prev = batch["physical"][:, j-1].double() if j else torch.zeros_like(actions[:, 0])
    return sm.candidate(batch["z"][:, offset].clone(), initial, prev, actions,
                        batch["prediction"][:, offset].clone(), motion)


def all_windows(batch: dict, motion: sm.Motion) -> sm.Inputs:
    """Window-major order, with the complete set of clips at each offset."""
    windows = [inputs(batch, motion, i) for i in range(5)]
    return sm.Inputs(*(torch.cat(v, 0) for v in zip(*windows, strict=True)))


def training(batch: dict, features: sm.Inputs) -> tuple:
    labels = []
    for t in range(5):
        truth, valid = sm.od.target(batch["measured"][:, t], batch["measured"][:, t+1:t+6])
        labels.append(sm.Targets(batch["z"][:, t+1:t+6], truth.float(), valid))
    y = sm.Targets(*(torch.cat(v, 0) for v in zip(*labels, strict=True)))
    ok = y.valid.any(-1)
    rms = sm.od.increments(features.start, features.rollout)[ok].double().square().mean().sqrt()
    scale = (y.codes[ok]-features.rollout[ok]).double().square().mean((0, 2)).sqrt()
    return y, ok, float(rms), scale


def schedule(groups: np.ndarray, valid: np.ndarray, seed: int, steps: int) -> np.ndarray:
    """Each eligible scene receives equal probability, regardless of video count."""
    if (groups.ndim != 1 or valid.shape != (5*len(groups),) or valid.dtype != bool
            or steps < 4 or seed not in (0, 1, 2) or not valid.any()):
        raise ValueError("Invalid scene selection")
    rows = np.tile(groups, 5)
    options = [np.flatnonzero(valid & (rows == k)) for k in np.unique(groups)]
    if not all(len(v) for v in options):
        raise ValueError("A training scene has no valid windows")
    sizes = np.array([len(v) for v in options])
    rng = np.random.default_rng(213061+seed)
    choices = rng.integers(len(options), size=(steps, 128))
    index = np.r_[0, sizes.cumsum()[:-1]][choices]+rng.integers(sizes[choices])
    return np.concatenate(options)[index]


def optimize(net: sm.ScenePredictor, x: sm.Inputs, y: sm.Targets, schedule: np.ndarray) -> np.ndarray:
    """One graph per fit with explicit row tensors, optimizer step counts and loss trace."""
    steps = len(schedule)
    indices = torch.as_tensor(schedule, device="cuda:0")
    rows = indices[0].clone()
    params = list(net.parameters())
    opt = torch.optim.AdamW(params, lr=.002, weight_decay=.001, capturable=True, fused=True)
    log = torch.empty((steps, 5), device=rows.device)

    def step():
        opt.zero_grad(set_to_none=True)
        terms = sm.training_loss(net, x.select(rows), y.select(rows))
        terms[0].backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        return torch.cat((terms.detach(), norm[None]))

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(steps):
            rows.copy_(indices[i])
            if i < 3:
                log[i].copy_(step())
            else:
                if i == 3:
                    with torch.cuda.graph(graph, stream=stream):
                        result = step()
                graph.replay()
                log[i].copy_(result)
    torch.cuda.current_stream().wait_stream(stream)
    trace = log.cpu().numpy()
    count = [int(p["step"].item()) for p in opt.state.values()]
    check(len(count) == len(params) and set(count) == {steps} and np.isfinite(trace).all(),
          "Nonfinite or incomplete training")
    return trace


def tensor(d: dict) -> dict:
    return {k: torch.as_tensor(v, device="cuda:0") for k, v in d.items()}


def queries(book, cache, receipt, motion: sm.Motion, part: str) -> tuple:
    batch = tensor(book.clips(part, FIELDS))
    first = first_sensor(cache, receipt, part).cuda()
    return all_windows(batch, motion), inputs(batch, motion, 0, first), sm.od.observed(first)


def online(x: sm.Inputs, out: sm.Forecast) -> dict:
    """Read only the endpoint that has been reached. Evaluate subsequent plans separately."""
    n = len(x.start)//5
    primary = sm.Forecast(*(t[:n] for t in out))
    results = {k: [] for k in sm.ONLINE}
    for i in range(1, 5):
        pos = slice(i*n, (i+1)*n)
        h = sm.record(x.start[:n], primary, x.start[pos], i)
        y = sm.Forecast(*(t[pos] for t in out))
        for name in sm.ONLINE:
            results[name].append(sm.apply(h, x.start[pos], y, name)[:, -1])
    return {k: torch.stack(v).cpu().numpy() for k, v in results.items()}


@torch.no_grad()
def predict(net: sm.ScenePredictor, items: tuple) -> dict:
    raw, first, ok = items
    result = {}
    for mode in ("keep", *sm.ABLATIONS) if net.variant == "ring" else ("keep",):
        key = net.variant if mode == "keep" else mode
        pred = net(raw, mode)
        result[key+"_pose"] = pred.pose.cpu().numpy()
        result[key+"_codes"] = pred.codes.cpu().numpy()
        if key == "ring":
            result.update({"online_"+k: y for k, y in online(raw, pred).items()})
        deployed = net(first, mode)
        result[key+"_first_pose"] = torch.where(ok[:, None, None], deployed.pose, 0.).cpu().numpy()
        result[key+"_first_codes"] = torch.where(ok[:, None, None], deployed.codes, first.rollout).cpu().numpy()
    check(all(np.isfinite(v).all() for v in result.values()), "Nonfinite candidate")
    return result


def main() -> None:
    args, gpu = data.video.options(), data.lewm.visual.setup()
    cfg, book, spatial, receipt = source(args.pilot, gpu)
    root, cache = paths(args.pilot)
    seal(root/"design.json", cfg, False)
    batch = tensor(book.clips("fit", FIELDS))
    response = sm.response_fit(batch["measured"], batch["physical"])
    x = all_windows(batch, response)
    y, ok, rms, scale = training(batch, x)
    targets = {part: queries(book, spatial, receipt, response, part) for part in data.PARTS[1:]}
    summary = dict(rms=rms, scale=scale.tolist(), response=[response.slope, response.boundary],
                   training=int(ok.sum()), valid=digest(ok.cpu().numpy()))
    models = {}
    for seed in cfg["seeds"]:
        order = schedule(book.families("fit"), ok.cpu().numpy(), seed, cfg["steps"])
        for kind in cfg["variants"]:
            key = f"{seed}-{kind}"
            file = root/"models"/(key+".json")
            ready = file.with_suffix(".verified.json") if args.verify else file
            if not (args.resume and ready.exists()):
                torch.manual_seed(861771+seed)
                net = sm.ScenePredictor(kind, rms, scale).cuda()
                trace = optimize(net, x, y, order)
                net.eval().requires_grad_(False)
                weights = archive.retain(cache/key/"weights.npz", archive.state(net), args.verify)
                fit = archive.retain(cache/key/"loss.npz", dict(trace=trace), args.verify)
                outputs = {p: archive.retain(cache/key/(p+".npz"), predict(net, items), args.verify)
                           for p, items in targets.items()}
                seal(file, dict(design=sha(root/"design.json"), seed=seed, arm=kind, schedule=digest(order),
                                training=fit, parameters=sum(v.numel() for v in net.parameters()),
                                weights=weights, outputs=outputs), args.verify)
                print("Submitted scene motion", key, flush=True)
            item = signed(file) if args.verify else read(file)
            check(item["schedule"] == digest(order) and item["design"] == sha(root/"design.json")
                  and item["arm"] == kind and item["seed"] == seed, "Wrong model or trajectory order")
            models[key] = sha(file)
    check(cfg == source(args.pilot, gpu)[0], "Changed training specification")
    seal(root/"submitted.json", dict(design=sha(root/"design.json"), models=models, **summary), args.verify)


if __name__ == "__main__":
    main()
