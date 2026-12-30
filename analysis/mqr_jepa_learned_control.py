"""Reconstruct the policy and causal predictor for each new plan, then execute physical forks."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_late_control as late
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_learned_control as run

train, lh = run.train, run.lh
OUTPUT = run.frames.OUT/"learned_control.json"
EARLIEST = dict.fromkeys(run.ARMS, 31)
EARLIEST["frozen"] = 51


@torch.inference_mode()
def verify_cell(model, nets: dict, key: str, row: dict, meta: dict) -> dict:
    """Recompute Direct's aligned action history independently of rollout_one_step."""
    data = run.enc.load(key, meta)
    records = run.load(key, row["arrays"])
    to_device = lambda x: torch.as_tensor(x, device=run.DEVICE)
    slots = to_device(data["slots"][100:])
    first = lh.Plan(*(to_device(data[k][:100]) for k in ("start", "goal", "path", "commands")))
    z, goal, initial = (to_device(data[k][100:]) for k in ("start", "goal", "previous"))
    check((row["weight"], row["draw"], row["panel"]) == (meta["weight"], meta["draw"], meta["panel"])
          and row["replanned"] == len(slots) and np.array_equal(records["slots"], data["slots"][100:])
          and np.array_equal(records["commands"][0], data["commands"][100:])
          and np.array_equal(inverse_transform(records["commands"], np.asarray(meta["scaler"])),
                             records["physical"]), "Different physical plan")
    stats = {name: len(calls) for name, calls in row["calls"].items()}
    check(stats == dict(encoder=0, action_encoder=10, intent_actor=5, predictor=5),
          "Different recurrence query budget")
    size = model.predictor.pos_embedding.shape[1]
    errors = {}
    for i, name in enumerate(run.ARMS):
        cmd, inputs, delta, path = (to_device(records[k][i]) for k in ("commands", "input", "delta", "path"))
        states = torch.cat((z[:, None], path), dim=1)
        for j in range(5):
            prev = initial if j == 0 else cmd[:, j-1]
            vector = model.goal_intent(inputs[:, j], goal, 5-j)
            feat = model.action_encoder(prev[:, None])[:, -1]
            y = model.intent_actor.action_mean(inputs[:, j], vector, feat)
            check(torch.equal(y+delta[:, j], cmd[:, j]), f"Incorrect actor {name} {j}")
            prefix = slice(max(0, j+1-size), j+1)
            encoded = model.action_encoder(cmd[:, prefix].contiguous())
            nxt = model.predict(states[:, prefix], encoded)[:, -1]
            check(torch.equal(nxt, path[:, j]), f"Unmatched JEPA prediction {name} {j}")
        net = nets.get(train.branch(name)[0])
        history = train.retained(name, net, first, slots, z)
        plan = lh.Plan(z, goal, path, cmd)
        result, direct_delta = train.predict(plan, name, net, history)
        check(torch.equal(inputs[:, 0], z) and not delta[:, 0].any(), "Changed the first block")
        if name == "first_only":
            check(torch.equal(inputs[:, 2:], path[:, 1:4]), "Unrequested extra revision")
            result = torch.cat((result[:, :1], path[:, 1:]), 1)
        error = float((result[:, :4]-inputs[:, 1:]).abs().max())
        residual = float((direct_delta[:, :4]-delta[:, 1:]).abs().max())
        check(max(error, residual) < 2.e-5, "Full trajectory changes an earlier calibration "+name)
        errors[name] = dict(correction=error, direct_residual=residual,
                            changed_prediction=int((path != to_device(records["path"][0])).any(2).any(1).sum()),
                            changed_input=int((inputs != states[:, :5]).any(2).any(1).sum()))
    for name, n in (("swap_current", 3), ("first_only", 2)):
        base = records["commands"][run.ARMS.index("ring"), :, :n]
        probe = records["commands"][run.ARMS.index(name), :, :n]
        check(np.array_equal(base, probe), "Different decision before intervention")
    return errors


def verify_network() -> dict:
    import stable_worldmodel as swm
    from sdpa_policy import sdpa_kernel_context

    gpu = run.e1.bind_gpu()
    source, rows = read(train.OUTPUT), read(run.OUTPUT)
    check(rows["gpu"] == source["gpu"] == gpu and rows["code"] == run.versions()
          and source["code"] == train.versions() and list(EARLIEST) == rows["arms"], "Changed plans")
    panels = train.prior.inputs()[0]
    result = {}
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            checkpoint = run.e1.checkpoint(run.enc.HOME, "pusht", w)
            sha = run.e1.sha256_file(run.enc.HOME/"checkpoints"/checkpoint)
            model = swm.wm.utils.load_pretrained(checkpoint).requires_grad_(False).eval().to(run.DEVICE)
            nets = train.restore(w, source["weights"][str(w)])
            for key, row in sorted(rows["panels"].items()):
                if row["weight"] != w:
                    continue
                check(panels[key]["checkpoint"] == sha and key in source["evaluation"], "Unpaired fork")
                result[key] = verify_cell(model, nets, key, row, panels[key])
                print("Rechecked controls", key, flush=True)
            del nets, model
            gc.collect()
            torch.cuda.empty_cache()
    check(len(result) == 36, "Unverified batch")
    return result


def summarize(replayed: dict) -> dict:
    result = {}
    for panel in ("validation", "replication"):
        group = [r for r in replayed["rows"] if r["panel"] == panel and r["steps"] > 25]
        changed, full = {}, {}
        for name in run.ARMS:
            changed[name] = sum(r["results"][name]["executed"] != r["results"]["ring"]["executed"]
                                for r in group)
            full[name] = sum(r["results"][name]["plan"] != r["results"]["ring"]["plan"] for r in group)
            for row in group:
                a, b = row["results"]["ring"], row["results"][name]
                check(a["executed"] != b["executed"] or (a["stop"], a["success"]) == (b["stop"], b["success"]),
                      "Unexplained physical difference")
        result[panel] = dict(issued_vs_ring=changed, plan_vs_ring=full)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--verify", action="store_true")
    opts = parser.parse_args()
    audit = verify_network()
    evidence = late.replay(run, EARLIEST, ("frozen", "ring", "gru", "action", "erase_both", "query_cache"),
                           opts.workers)
    paths = (Path(__file__), Path(late.__file__), Path(late.physical.__file__), run.OUTPUT)
    evidence.update(controls=audit, changes=summarize(evidence),
                    code={str(p.relative_to(ROOT)): run.e1.sha256_file(p) for p in paths})
    run.frames.save(OUTPUT, evidence, opts.verify)
    print("Verified 36 learned controls and 3600 development forks")
