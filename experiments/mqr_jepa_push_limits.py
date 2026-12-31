"""Check the released PushT solutions with and without enforcing the declared command box."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_lewm_pusht as base
from experiments.mqr_jepa_push_adapt import advance

archive, seal = base.archive, base.seal
MODES = ("native", "limited")


def paths(args) -> tuple[Path, Path]:
    if args.pilot:
        folder = base.CACHE/"limits"/f"trial{args.pilot}"
        return folder, folder/"arrays"
    return base.OUT/"limits"/args.part, base.CACHE/"limits"/args.part


def inputs(args) -> tuple:
    upstream, cfg, dataset, scale, power, details = base.inputs(args)
    prior = type(args)(part="pilot", pilot=3, verify=False) if args.pilot else args
    root, path = base.paths(prior)
    record = signed(root/"submitted.json")
    check(record["design"] == sha(root/"design.json") and
          signed(root/"audit.json")["submitted"] == sha(root/"submitted.json")
          and read(root/"design.json") == dict(details, pilot=prior.pilot), "Unverified first plan")
    raw = {m:archive.retrieve(path/(m+".npz"), record["records"][m]) for m in base.motor.BASIS}
    files = (Path(__file__), ROOT/"experiments/mqr_jepa_push_adapt.py", ROOT/"analysis/mqr_jepa_push_limits.py",
             ROOT/"analysis/mqr_jepa_push_limits_protocol.md", ROOT/"test_mqr_jepa_push_limits.py")
    spec = dict(part=args.part, pilot=args.pilot, source=sha(root/"audit.json"), groups=list(raw),
                modes=list(MODES), code={str(p.relative_to(ROOT)):sha(p) for p in files})
    if args.part == "public":
        dev = base.OUT/"limits/dev"
        check(signed(dev/"audit.json")["submitted"]==sha(dev/"submitted.json")
              and read(dev/"design.json")["code"]==spec["code"], "Inconsistent limits check")
    return upstream, cfg, dataset, scale, power, details, spec, raw


def first_queue(command: np.ndarray, scale) -> np.ndarray:
    """All 25 optimized actions, including entries censored by earlier termination."""
    check(command.ndim == 3 and command.shape[1:] == (5,10) and np.isfinite(command).all(),
          "Missing original command")
    q = scale.inverse_transform(command.copy().reshape(-1,2)).reshape(len(command),25,2)
    return np.ascontiguousarray(q.transpose(1,0,2))


def emit(u: np.ndarray, mode: str, terminated: np.ndarray | None = None) -> np.ndarray:
    """Treat the upstream NaN sentinels as inactive rows, never as executable requests."""
    live = np.ones(len(u),bool) if terminated is None else ~np.asarray(terminated,bool).reshape(-1)
    if (mode not in MODES or u.ndim != 2 or u.shape[1] != 2 or live.shape != (len(u),)
            or not np.isfinite(u[live]).all()):
        raise ValueError("Expected finite requests from a declared mode")
    return u.clip(-1., 1.) if mode=="limited" else u.copy()


def policy(upstream, cfg, solver, scale, first: np.ndarray, mode: str, frames: dict):
    class Capped(upstream.swm.policy.WorldModelPolicy):
        index = 0

        def get_action(self, info_dict, **kwargs):
            step = self.index
            self.index += 1
            if step in (0,25):
                prefix = "replan_" if step else ""
                for k in ("pixels","goal"):
                    frames[prefix+k] = info_dict[k][:,-1].copy()
            if step < 25:
                return emit(first[step], mode)
            u = super().get_action(base.images_only(info_dict), **kwargs)
            return emit(u, mode, info_dict.get("terminated"))

    return Capped(solver=solver, config=upstream.swm.PlanConfig(**cfg.plan_config),
                  process={"action":scale}, transform={k:upstream.img_transform(cfg) for k in ("pixels","goal")})


@torch.inference_mode()
def collect(upstream, cfg, dataset, scale, details, controller, original: dict, mode: str) -> dict:
    frames, stages = {}, []
    solver = base.make_solver(upstream,cfg,controller,stages)
    first = first_queue(original["0_command"],scale)
    advance(solver.torch_gen, first.shape[1])
    actor = policy(upstream,cfg,solver,scale,first,mode,frames)
    out = base.replay_world(upstream,cfg,dataset,details,actor)
    out.update(frames)
    check(len(stages)==int(len(out["sent"])>25), "Unexpected planning stages")
    if stages:
        active = out["alive"][25]
        check(len(stages[0]["command"])==active.sum() and
              np.array_equal(out["replan_pixels"][active],out["cameras"][4,active]) and
              np.array_equal(out["replan_goal"][active],original["goal"][active]), "Incorrect new image")
        out.update({"1_"+k:v for k,v in stages[0].items()})
    check(np.array_equal(out["goal"],original["goal"]) and np.array_equal(out["pixels"],original["pixels"]),
          "Changed initial images")
    if mode == "native":
        for k, a in original.items():
            if not k.startswith("0_"):
                check(np.array_equal(out[k],a), "Different unmodified control "+k)
    else:
        check(abs(out["sent"]).max()<=1., "Limit not enforced")
    return out


def main() -> None:
    args = base.options()
    upstream,cfg,dataset,scale,power,details,spec,raw = inputs(args)
    folder,cache = paths(args)
    seal(folder/"design.json",spec,False)
    net = base.released.model()
    records = {}
    for k,x in raw.items():
        records[k] = {}
        for mode in MODES:
            controller = base.Recorder(net,k,power)
            out = collect(upstream,cfg,dataset,scale,details,controller,x,mode)
            records[k][mode] = archive.retain(cache/k/(mode+".npz"),out,args.verify)
            print("Submitted command check",k,mode,flush=True)
    seal(folder/"submitted.json",dict(design=sha(folder/"design.json"),records=records),args.verify)


if __name__ == "__main__":
    main()
