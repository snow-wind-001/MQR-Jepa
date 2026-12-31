"""Deploy the qualified foreground readout on the initial image of each forecast."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_scene_motion as fit
from experiments import mqr_jepa_scene_reader as vision

data, seal, archive, sm = fit.data, fit.seal, fit.archive, fit.sm


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        p = data.base.CACHE/"scene_bridge"/f"trial{pilot}"
        return p, p/"arrays"
    return data.base.OUT/"scene_bridge", data.base.CACHE/"scene_bridge"


def sources(pilot: int, gpu: str) -> tuple:
    trial = int(bool(pilot))
    vr, vc = vision.paths(trial)
    mr, mc = fit.paths(trial)
    design, book, _ = vision.source(trial, gpu)
    motion = fit.source(trial, gpu)[0]
    for r, spec in ((vr, design), (mr, motion)):
        check(read(r/"design.json") == spec and signed(r/"submitted.json")["design"] == sha(r/"design.json")
              and signed(r/"audit.json")["submitted"] == sha(r/"submitted.json"), "Unverified parent")
    learned = signed(mr/"submitted.json")
    status = signed(vr/"audit.json")
    check(status["passed"] or pilot, "Unqualified reader")
    arrays = signed(vr/"submitted.json")["arrays"]["balanced"]
    weights = archive.retrieve(vc/"balanced.npz", arrays)
    weights.pop("trace")
    files = (Path(__file__), Path(vision.__file__), Path(fit.__file__), Path(vision.sr.__file__),
             ROOT/"analysis/mqr_jepa_scene_bridge_protocol.md", ROOT/"analysis/mqr_jepa_scene_bridge.py",
             ROOT/"test_mqr_jepa_scene_bridge.py")
    cfg = dict(pilot=pilot, gpu=gpu, models=sha(mr/"audit.json"), reader=sha(vr/"audit.json"),
               source=book.identity, seeds=motion["seeds"], variants=motion["variants"],
               masks=motion["interventions"], gates=signed(mr/"audit.json")["eligible"],
               files={str(k.relative_to(ROOT)): sha(k) for k in files})
    return cfg, book, weights, learned


def parameters(pilot: int, fit_info: dict, seed: int, kind: str) -> dict:
    root, cache = fit.paths(int(bool(pilot)))
    key = f"{seed}-{kind}"
    file = root/"models"/(key+".json")
    record = signed(file)
    check(fit_info["models"][key] == sha(file) and record["arm"] == kind and record["seed"] == seed and
          record["design"] == fit_info["design"], "Changed model")
    return archive.retrieve(cache/key/"weights.npz", record["weights"])


def observe(x: dict) -> tuple[np.ndarray, ...]:
    """Take owned copies before inference. Discard the second grid and noncausal labels."""
    return tuple(v.copy() for v in (x["late"][:, 0], x["z"][:, 0], x["physical"][:, :25],
                                    x["prediction"][:, 0]))


def inputs(head, patch: np.ndarray, start: np.ndarray, action: np.ndarray, forecast: np.ndarray,
           response: list, device: str = "cuda:0") -> tuple:
    estimates = [head.decode(patch[t:t+16]) for t in range(0, len(patch), 16)]
    pose, ok = (torch.as_tensor(np.concatenate(a), device=device) for a in zip(*estimates, strict=True))
    u = torch.as_tensor(action, dtype=torch.double, device=device)
    x = sm.candidate(torch.as_tensor(start, device=device), sm.as_image(pose, ok), torch.zeros_like(u[:, 0]),
                     u, torch.as_tensor(forecast, device=device), sm.Motion(*response))
    return x, pose, ok


def forecast(net: sm.ScenePredictor, items: tuple) -> dict:
    x, pose, valid = items
    output = {}
    for mode in ("keep", *sm.ABLATIONS) if net.variant == "ring" else ("keep",):
        key = net.variant if mode == "keep" else mode
        y = net(x, mode)
        output[key+"_pose"] = torch.where(valid[:, None, None], y.pose, 0.).cpu().numpy()
        output[key+"_codes"] = torch.where(valid[:, None, None], y.codes, x.rollout).cpu().numpy()
    return output


@torch.inference_mode()
def main() -> None:
    import cv2
    cv2.setNumThreads(1)
    args, gpu = data.video.options(), data.lewm.visual.setup()
    cfg, book, weights, learned = sources(args.pilot, gpu)
    root, cache = paths(args.pilot)
    seal(root/"design.json", cfg, False)
    head = vision.sr.VisibleHead.load(weights)
    records = {}
    for part in data.PARTS[1:]:
        batch = observe(book.clips(part, ("late", "z", "physical", "prediction")))
        items = inputs(head, *batch, learned["response"])
        for seed in cfg["seeds"]:
            label = f"{part}-{seed}"
            outputs = dict(values=items[1].cpu().numpy(), valid=items[2].cpu().numpy())
            for kind in cfg["variants"]:
                net = sm.ScenePredictor(kind, learned["rms"], torch.tensor(learned["scale"])).cuda()
                params = parameters(args.pilot, learned, seed, kind)
                net.load_state_dict({k: torch.from_numpy(v) for k, v in params.items()})
                outputs.update(forecast(net.eval(), items))
            records[label] = archive.retain(cache/(label+".npz"), outputs, args.verify)
            print("Submitted first-window forecasts", label, flush=True)
    check(cfg == sources(args.pilot, gpu)[0], "Changed reader or motion model")
    seal(root/"submitted.json", dict(design=sha(root/"design.json"), outputs=records), args.verify)


if __name__ == "__main__":
    main()
