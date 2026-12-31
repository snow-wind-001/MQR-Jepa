"""Evaluate the online momentum policy through native LeWM World.evaluate."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_reacher_repeat as study
from mqr.jepa import lewm_reacher as live

native, seal, archive = study.native, study.seal, study.archive


def paths(pilot: int) -> tuple[Path, Path]:
    if pilot:
        root = native.CACHE/"live"/f"trial{pilot}"
        return root, root/"arrays"
    return native.OUT/"live", native.CACHE/"live"


def inputs(pilot: int) -> tuple:
    upstream, cfg, dataset, scale, spec = native.inputs(SimpleNamespace(part="dev", pilot=0))
    e, t = np.divmod(np.arange(2010000), 201)
    panels = native.partition(e, t, np.full(10000, 201))
    groups = {k: dict(selection=panels[k].tolist(), seed=native.SEEDS[k])
              for k in (("pilot",) if pilot else ("public", "dev"))}
    if not pilot:
        groups.update({str(i): group for i, group in enumerate(study.allocation(study.permitted(), 0))})
    files = (Path(__file__), Path(live.__file__), Path(study.__file__), ROOT/"test_mqr_jepa_reacher_live.py",
             ROOT/"analysis/mqr_jepa_reacher_live_protocol.md", ROOT/"analysis/mqr_jepa_reacher_live.py")
    config = dict(pilot=pilot, groups=groups, common=spec["common"],
                  files={str(k.relative_to(ROOT)): sha(k) for k in files})
    return upstream, cfg, dataset, scale, config


def observe(actor: live.MomentumPolicy, execute) -> dict:
    """The evaluator can copy outputs from each planning call but supplies no labels."""
    take = actor.recorder.take
    stages = []

    def capture(n):
        plan = take(n)
        stages.append(tuple(a.detach().cpu().numpy().copy() for a in plan))
        return plan

    with patch.object(actor.recorder, "take", capture):
        result = execute()
    active = result["alive"]
    expected = sum(int(mask.sum()) for mask in active[::25])
    check(actor.recorder.calls == 30*expected and len(stages) == len(active[::25]), "Changed CEM budget")
    out = {k: result[k] for k in ("alive", "sent", "hit", "success")}
    for j, (trajectory, commands) in enumerate(stages):
        out[f"path_{j}"], out[f"mean_{j}"] = trajectory, commands
    return dict(**out, impulse=actor.equivalent, history=actor.history)


@torch.inference_mode()
def main() -> None:
    args = study.options()
    upstream, template, dataset, scale, cfg = inputs(args.pilot)
    root, cache = paths(args.pilot)
    seal(root/"design.json", cfg, False)
    model = upstream.swm.wm.utils.load_pretrained(template.policy).eval().requires_grad_(False).cuda()
    model.interpolate_pos_encoding = True
    records = {}
    for key, group in cfg["groups"].items():
        path = root/(key+".json")
        ready = path.with_suffix(".verified.json") if args.verify else path
        if not (args.resume and ready.exists()):
            local, spec = study.local(template, group)
            actor = live.MomentumPolicy.create(model, scale, upstream.img_transform(local), seed=group["seed"])
            with native.native.renderer() as gl:
                result = observe(actor, lambda: native.base.replay_world(upstream, local, dataset, spec, actor))
            sig = archive.retain(cache/(key+".npz"), result, args.verify)
            seal(path, dict(design=sha(root/"design.json"), group=key, actions=sig, gl=gl,
                            rounds=actor.recorder.calls), args.verify)
            print("Submitted live Reacher", key, flush=True)
        item = signed(path) if args.verify else read(path)
        check(item["design"] == sha(root/"design.json") and item["group"] == key, "Stale live run")
        records[key] = sha(path)
    seal(root/"submitted.json", dict(design=sha(root/"design.json"), groups=records), args.verify)


if __name__ == "__main__":
    main()
