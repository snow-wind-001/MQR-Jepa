"""Check the compact online actuator-delay observer on unchanged MuJoCo episodes."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, read
from experiments import mqr_jepa_delay_start as original
from mqr.jepa import delay_runtime as runtime

low = original.first.low
OUT = low.OUT/"delay_runtime"
MODES = ("blind_body", "blind_jepa")


def dependencies(seed: int) -> dict:
    files = [Path(__file__), Path(runtime.__file__), ROOT/"analysis/mqr_jepa_delay_runtime_protocol.md",
             original.OUT/f"audit-{seed}.json"]
    return {**original.sources(seed), **{str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in files}}


@contextmanager
def observe_cost(model):
    """Count real rows, including padded slots, separately for all learned operators."""
    names = ("encoder", "propose", "forward_model", "correct")
    measurements = {key: {"calls": 0, "rows": 0} for key in names}

    def hook(key):
        def record(module, args):
            measurements[key]["calls"] += 1
            measurements[key]["rows"] += len(args[0])
        return record

    handles = [getattr(model, k).register_forward_pre_hook(hook(k)) for k in names]
    try:
        yield measurements
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def deploy():
    """Reuse the exact simulator loop. Mark the intentionally absent audit loss as NaN."""
    instances = []

    class Bridge(runtime.DelayAwarePolicy):
        # Simulator compatibility only. Counts are measured by the hooks above.
        calls = rows = encodes = linear_rows = steps = 0

        def __init__(self, model, ref, side, arm):
            check(arm in MODES, "Unknown mode")
            super().__init__(model, ref, side, rollout=arm.removeprefix("blind_"))
            self.peak = self.state_bytes()
            instances.append(self)

        def issue(self, body):
            u = super().step(body)
            self.peak = max(self.peak, self.state_bytes())
            self.steps += 1
            return u, self.delay

        def observe(self, body):
            super().observe(body)
            self.peak = max(self.peak, self.state_bytes())
            return body.new_full((len(body),), float("nan"))

    with patch.object(original.policy, "Executor", Bridge):
        yield instances


def run(seed: int, verify: bool) -> None:
    arrays, meta = low.starts.load(seed)
    model = original.first.live.options.frozen(seed, "jepa")
    ref = original.policy.Reference.fit(model, low.source_data(arrays))
    net = model.fingerprint()
    envs = [low.starts.environment() for _ in range(original.B)]
    before = dependencies(seed)
    accepted = read(original.OUT/f"audit-{seed}.json")
    results = {}
    for panel in original.BLOCKS:
        signs, item = original.first.committed(seed, panel, model)
        physical = low.subset(arrays, item["block"])
        for lag, arm in product(original.LAGS, MODES):
            path = original.OUT/f"cell-{seed}-{panel}-{lag}.json"
            row = read(path)
            check(sha256(path.read_bytes()).hexdigest() == accepted["cells"][f"{panel}_{lag}"]["receipt"] and
                  row["sources"] == original.sources(seed) and row["starts"] == meta["sha256"] and
                  row["signs"] == original.digest(signs) and row["model"] == net, "Reference changed")
            with observe_cost(model) as cost, deploy() as slots:
                data, _ = original.trial(envs, physical, meta["fields"], signs, model, ref, lag, arm)
            active = np.arange(original.T)[None] < data["duration"][:, None]
            errors = data.pop("error")
            check(np.isnan(errors[active]).all() and (errors[~active] == -1.).all(), "Unexpected diagnostics")
            actual = {k: original.digest(v) for k, v in data.items()}
            control = row["arms"][arm]
            expected = {k: v for k, v in control["sha256"].items() if k != "error"}
            check(actual == expected, f"Different {panel}/{lag}/{arm} fields: "+
                  str([k for k in expected if actual.get(k) != expected[k]]))
            n = sum(op.steps for op in slots)
            check(n == control["cost"]["steps"] == cost["propose"]["calls"] == cost["correct"]["calls"]
                  and cost["forward_model"]["rows"] <= control["cost"]["rows"]
                  and cost["encoder"]["calls"] <= control["cost"]["encodes"], "Wrong inference cost")
            results[f"{panel}_{lag}_{arm}"] = dict(verified=actual, network=cost, reference=control["cost"],
                    n=len(signs), success=int(data["success"].sum()), active=int(active.sum()),
                    max_live_tensor_bytes_per_slot=max(op.peak for op in slots)//original.B)
        print("VERIFIED" if verify else "CHECKED", seed, panel, flush=True)
    check(before == dependencies(seed) and net == model.fingerprint(), "Sources changed")
    low.write(OUT/f"seed-{seed}.json", dict(seed=seed, inputs=before, model=net, cells=results), verify)


def aggregate(verify: bool) -> None:
    reports = []
    for seed in original.SEEDS:
        r = read(OUT/f"seed-{seed}.json")
        check(r["seed"] == seed and r["inputs"] == dependencies(seed), "Changed seed")
        reports.append(r)
    out = {}
    for arm in MODES:
        for label, lags in (("all", original.LAGS), ("nonzero", range(1,6)), ("no_delay", (0,))):
            cells = [r["cells"][f"{panel}_{lag}_{arm}"] for r, panel, lag in product(reports, original.BLOCKS, lags)]
            v = {k: sum(x[k] for x in cells) for k in ("n", "success", "active")}
            v["peak_bytes"] = max(x["max_live_tensor_bytes_per_slot"] for x in cells)
            for op, key in (("encoder","encodes"), ("forward_model","calls")):
                old = sum(x["reference"][key] for x in cells)
                new = sum(x["network"][op]["calls"] for x in cells)
                old_rows = sum(x["reference"]["rows"] for x in cells) if op == "forward_model" else old*original.B
                rows = sum(x["network"][op]["rows"] for x in cells)
                v[op] = dict(old_calls=old, new_calls=new, old_rows=old_rows, new_rows=rows)
            out[f"{arm}_{label}"] = v
            print(arm, label, v, flush=True)
    low.write(OUT/"summary.json", dict(arms=out, scope="action_equivalence_no_additional_independent_trials",
              sources={str(s):sha256((OUT/f"seed-{s}.json").read_bytes()).hexdigest() for s in original.SEEDS}), verify)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seeds", nargs="+", choices=original.SEEDS, type=int)
    group.add_argument("--summary", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.summary:
        aggregate(args.verify)
    else:
        for s in args.seeds:
            run(s, args.verify)
