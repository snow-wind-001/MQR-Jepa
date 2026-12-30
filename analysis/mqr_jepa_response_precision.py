"""Recheck locked responses with scalar-JEPA VJPs using a derivative graph."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
from typing import Iterator

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_temporal_response as audit
from analysis.mqr_jepa_intact_audit import check, read

ref, trial, sha, save = audit.ref, audit.trial, audit.sha, audit.clips.save
ORIGINAL = ref.independent
VERIFY = ref.verify
PRIOR = {
    "design.json":"e61af64b12bcc0e90e41b9c18a90df75a4d3412a76ff826092c1219e8c1b5b52",
    "submitted.json":"f733d3492bf49f50857ac5196b86208149a9f7d9d50e1e0136f3ffbd3ddd310a",
    "submitted.verified.json":"30b9e772feea17773c8d55bcbb9d252d1c5334f5e1bdac51cf5b03dabae53838",
}
FAILURE = "f19a70aaecf22ef08daeb679136305a5aec0217ddbd9a1e1b3d23c24b2b86e6f"


@torch.enable_grad()
def scalar(model, traj: tuple, error: np.ndarray, mode: str, device: str) -> tuple:
    """Rebuild a single-leaf scalar loss, retain the graph and independently call JVP."""
    z, u = [torch.as_tensor(x, device=device) for x in traj]
    u = u.detach().requires_grad_()
    path = ref.raw.graph(model, z[:, 0], u)
    check(torch.equal(path, z), "Nominal predictions disagree")
    residual = torch.as_tensor(error, device=device)
    objective = .5*((path[:, -1]-path[:, -1].detach())+residual).square().sum()
    derivative, = torch.autograd.grad(objective, u, create_graph=True)
    g = derivative.detach().cpu().numpy()
    d = ref.basis(traj, g, mode)

    def end(control):
        return ref.raw.graph(model, z[:, 0], control)[:, -1]
    columns = []
    for axis in np.moveaxis(d, -1, 0):
        value, tangent = torch.autograd.functional.jvp(end, u, torch.as_tensor(axis, device=device))
        check(torch.equal(value, z[:, -1]), "JVP changed the nominal proposal")
        columns.append(tangent.cpu().numpy())
    return g, d, np.stack(columns, -1)


def discrepancy(actual: np.ndarray, expected: np.ndarray) -> dict:
    """Apply the original per-row norm threshold without a batch average."""
    check(actual.shape==expected.shape and actual.dtype==expected.dtype
          and np.isfinite(actual).all() and np.isfinite(expected).all(), "Incompatible gradients")
    size = lambda a: np.linalg.norm(a.astype(float).reshape(len(a), -1), axis=1)
    delta = size(actual-expected)
    ratio = delta/(1.e-7+1.e-4*size(expected))
    return dict(rows=len(actual), failed=np.flatnonzero(ratio>1.).tolist(),
                gap=float(delta.max()), relative_to_bound=float(ratio.max()))


def both(model, traj: tuple, goal: np.ndarray, plan: dict, mode: str, context: tuple | None,
         device: str = "cuda") -> dict:
    """Keep every original plan test and add the earlier first-order numerical errors."""
    check(ref.independent is scalar, "Wrong graph context")
    result = VERIFY(model, traj, goal, plan, mode, context, device)
    if mode != "direct":
        error, _, _ = ref.innovation(traj, goal, context)
        grad, d, response = ORIGINAL(model, traj, error, mode, device)
        first = ref.regress(traj, error, d, response, mode)
        first.update(gradient=grad, response=response)
        result["first_order"] = {name:discrepancy(plan[name], x) for name,x in first.items()}
    return result


@contextmanager
def graph_backend() -> Iterator[None]:
    """Scope the alternative backend to this single-threaded replay process."""
    check(ref.independent is ORIGINAL and ref.verify is VERIFY, "Nested graph replay")
    ref.independent, ref.verify = scalar, both
    try:
        yield
    finally:
        ref.independent, ref.verify = ORIGINAL, VERIFY


def provenance(scope: str, pilot: int) -> dict:
    folder, _ = trial.root(scope, pilot)
    code = (Path(__file__), ROOT/"analysis/mqr_jepa_response_precision_protocol.md",
            ROOT/"test_mqr_jepa_response_precision.py")
    source = {name:sha(folder/name) for name in PRIOR if not (pilot and "verified" in name)}
    if scope=="planar" and not pilot:
        file = ROOT/".external/jepa-study/log/temporal_response-planar-double-1.log"
        check(source==PRIOR and sha(file)==FAILURE, "Missing pre-correction submission or failure")
    return dict(source=source, code={str(p.relative_to(ROOT)):sha(p) for p in code},
                original_failure=FAILURE, scope=scope, pilot=pilot, torch=str(torch.__version__),
                cudnn=torch.backends.cudnn.allow_tf32, matmul=torch.backends.cuda.matmul.allow_tf32)


def main(args) -> None:
    folder, _ = trial.root(args.scope, args.pilot)
    provenance_file = folder/"graph_replay.json"
    pre = provenance(args.scope, args.pilot)
    if not args.pilot:
        save(provenance_file, pre, args.verify)
    with graph_backend():
        audit.audit(args)
    check(pre==provenance(args.scope, args.pilot), "Replay design changed during audit")
    if args.verify:
        path = folder/"outcomes.json"
        check(read(folder/"outcomes.verified.json")==dict(record=sha(path)), "Incomplete old verifier")
        save(folder/"graph_replay.verified.json", dict(record=sha(path), replay=sha(provenance_file)), False)
    print("Verified graph and first-order diagnostics", args.scope, flush=True)


if __name__=="__main__":
    main(trial.options(__doc__))
