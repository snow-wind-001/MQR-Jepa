"""Fit completed UR5 prefixes on GPU 0 and submit all actions before scoring."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_real_robust as robust
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_real_plan as build
from mqr.jepa import real_plan as policy

OUT = build.BASE/"submitted.json"
parent, e1 = build.parent, build.e1
DEVICE = build.fit.DEVICE
GATES = (policy.BASE, policy.ORIGINAL, policy.PRIMARY)


def versions() -> dict:
    paths = (Path(__file__), build.OUT, Path(robust.__file__), robust.exp.OUTPUT, robust.OUTPUT)
    return {**build.versions(), **{str(p.relative_to(ROOT)): e1.sha256_file(p) for p in paths}}


def inventory(gpu: str) -> tuple[dict, dict, dict]:
    receipts = read(build.OUT)
    ref, initial = build.audit.inventory()
    baseline = read(robust.exp.OUTPUT)
    spec = read(build.BASE/"design.json")
    check(receipts["design"] == e1.sha256_file(build.BASE/"design.json")
          and spec == dict(gpu=gpu, code=build.versions(), arms=list(build.ARMS), primary=policy.PRIMARY)
          and set(receipts["panels"]) == set(baseline["cells"]) == set(initial)
          and all(set(p) == set(build.GROUPS) for p in receipts["panels"].values())
          and baseline["code"] == robust.exp.sources()
          and read(robust.OUTPUT)["parent"] == e1.sha256_file(robust.exp.OUTPUT), "Unverified plans")
    return ref, receipts["panels"], baseline["cells"]


def inputs(label: str, key: str, batch: dict, receipt: dict) -> dict:
    check(receipt["inputs"] == {k: digest(v) for k, v in batch.items()}, "Changed visible history")
    result = build.fit.retrieve(build.path(label, key), receipt["outputs"])
    check(set(result) == {"ids", *(k+"_"+q for k in build.ARMS for q in ("z", "actions"))}
          and np.array_equal(batch["ids"], result["ids"]), "Unexpected plan coverage")
    return result


def value(x: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float64, device=DEVICE)


def features(items: dict, plans: dict, history: torch.Tensor) -> dict:
    z, goal = value(items["observed"]), value(items["goal"])
    path = {k: policy.describe(z[:, -1], goal, value(plans[k+"_z"]), value(plans[k+"_actions"]))
            for k in build.ARMS}
    measured = policy.describe(z[:, 0], z[:, -1], z[:, 1:], value(items["past"]))
    return policy.variants(path, history, measured)


def retained(label: str, group: str) -> Path:
    return build.CACHE/f"issued-{label}-{group}.npz"


def submit(label: str, group: str, ids: np.ndarray, values: dict, verify: bool) -> dict:
    rollouts = {k: v.cpu().numpy() for k, v in values.items()}
    check(all(v.shape == (len(ids), 25, 2) and np.isfinite(v).all() for v in rollouts.values())
          and all(np.max(np.abs(v.sum(1)-rollouts[policy.BASE].sum(1))) < 1.e-10
                  for v in rollouts.values()), "Command amount changed")
    return build.fit.retain(retained(label, group), dict(ids=ids, **rollouts), verify)


def stream(src: dict, items: dict, paths: dict) -> tuple[policy.Readout, dict, list, bool]:
    """Fit after each consecutive four episodes. No contemporaneous target enters infer."""
    ids = torch.as_tensor(src["starts"], device=DEVICE)
    z = value(src["z"][:, :6])
    change = z[:, 5]-z[:, 0]
    j = policy.pairs(ids)
    check(np.array_equal(ids[j].cpu().numpy(), items["ids"]), "Mismatched history positions")
    # This window's past is visible even if its predecessor was in the same batch.
    # Future labels go to the device separately after the decision digest.
    history = value(src["raw"][j.cpu().numpy()-1, :25])
    xtra = features(items, paths, history)
    errors, audit, rows = [], [], []
    head = None
    for batch in range(20):
        where = torch.nonzero(ids[j, 0]//4 == batch, as_tuple=True)[0]
        query = j[where]
        check(len(query) > 0, "No eligible examples")
        on = policy.admit(errors)
        if head is not None:
            commands = head.infer(change[query], history[where, -5:], {k: v[where] for k,v in xtra.items()})
        else:
            names = (policy.BASE, *xtra, *("test_"+k for k in policy.OVERRIDES))
            commands = {k: change.new_zeros(len(query), 25, 2) for k in names}
        commands["admitted"] = commands[policy.PRIMARY if on else policy.BASE]
        rows.append(commands)
        before = {name: digest(v.cpu().numpy()) for name, v in commands.items()}
        # Reveal only the current labels now. No loss from the batch can gate itself.
        n = int((ids[:, 0] < (batch+1)*4).sum())
        labels = value(src["raw"][:n, :25])
        target = labels[query]
        episodes = ids[query, 0]
        losses = {}
        for k in GATES:
            sq = (commands[k]-target).square().mean((1, 2))
            losses[k] = float(torch.stack([sq[episodes == h].mean() for h in episodes.unique()]).mean())
        errors.append(losses)
        m = int(where[-1])+1
        audit.append(dict(batch=batch, on=on, windows=len(where), completed=n, eligible=m,
                          submitted=before, errors=losses))
        head = policy.train(ids[:n], change[:n], labels, {k: v[:m] for k,v in xtra.items()})
    return head, {k: torch.cat([b[k] for b in rows]) for k in rows[0]}, audit, policy.admit(errors)


def held(head: policy.Readout, items: dict, paths: dict, stats: np.ndarray, on: bool) -> dict:
    """Queries include six observations, a goal and previously executed commands only."""
    history = value(items["past"]).reshape(-1, 25, 2)*value(stats[1])+value(stats[0])
    change = value(items["goal"])-value(items["observed"][:, 5])
    outputs = head.infer(change, history[:, -5:], features(items, paths, history))
    outputs["admitted"] = outputs[policy.PRIMARY if on else policy.BASE]
    return outputs


@torch.no_grad()
def run(verify: bool) -> None:
    gpu = e1.bind_gpu()
    reference, panels, baseline = inventory(gpu)
    spec = dict(gpu=gpu, code=versions(), comparisons=list(GATES))
    build.save(build.BASE/"readout_design.json", spec, verify)
    cells = {}
    for label, rec in panels.items():
        view, w = label.split("-s")
        src = parent.load(gpu, view, int(w), reference)
        visible = build.histories(src)
        train = {k: src["support"][k] for k in ("starts", "z", "raw", "statistics")}
        plans = inputs(label, "support", visible["support"], rec["support"])
        head, training, log, enabled = stream(train, visible["support"], plans)
        data = {"support": submit(label, "support", plans["ids"], training, verify)}
        for group in parent.signed.REGIMES:
            query = visible[group]
            candidate = held(head, query, inputs(label, group, query, rec[group]), train["statistics"], enabled)
            prior = robust.load(label+"-"+group, baseline[label]["groups"][group])
            check(np.array_equal(prior["ids"], query["ids"])
                  and np.max(np.abs(prior["fifo"][robust.ARMS.index("both")]
                                    - candidate[policy.BASE].cpu().numpy())) < 1.e-10, "Changed robust baseline")
            data[group] = submit(label, group, query["ids"], candidate, verify)
        cells[label] = dict(plans=data, updates=log, frozen=enabled,
                            columns={k: v.predict.shape[0] for k, v in head.increments.items()})
        print("Checked submitted plans", label, flush=True)
    check(versions() == spec["code"] and len(cells) == 6, "Changed data or models")
    build.save(OUT, dict(design=e1.sha256_file(build.BASE/"readout_design.json"), panels=cells), verify)
    print("Verified command submissions", len(cells))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--verify", action="store_true")
    run(args.parse_args().verify)
