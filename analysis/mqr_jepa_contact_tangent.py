"""Check analytic contact sensitivities against the original two-stage B actions on development data."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_object_control as original
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from mqr.jepa import contact_tangent as tangent

run, sha, fit, cp = original.run, original.sha, original.fit, original.run.cp
OUT = run.OUT/"cost"
DESTINATION = OUT/"agreement.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_contact_cost_protocol.md"


def versions() -> dict:
    files = (PROTOCOL, Path(__file__), Path(tangent.__file__), Path(cp.__file__),
             Path(cp.od.__file__), Path(run.__file__), Path(original.__file__),
             ROOT/"mqr/jepa/contact_schedule.py", ROOT/"test_mqr_jepa_contact_tangent.py",
             ROOT/"test_mqr_jepa_contact_agreement.py", run.OUT/"receipts.json", run.OUT/"design.json",
             run.study.OUT/"training.json", run.base.motion.OUT/"fit.json")
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


def past(archive, starts: list, expected: str) -> np.ndarray:
    """Read up to five commands strictly preceding each start, with episode-local zero padding."""
    result = np.zeros((len(starts), 5, 2), np.float32)
    for i,(e,t) in enumerate(starts):
        check(e >= 0 and t >= 0, "Invalid source row")
        if t:
            j = int(np.asarray(archive["ep_offset"][e]).item()) + t
            n = min(t,5)
            result[i,-n:] = np.nan_to_num(archive["action"][j-n:j])
    check(digest(result) == expected, "Issued history differs")
    return result


def model(w: int, book: dict) -> tangent.TangentPath:
    info, state = run.study.parameters(w, "ring", book)
    net = run.study.create(w, "ring", info["rms"], "cpu")
    net.load_state_dict({k:torch.from_numpy(a) for k,a in state.items()})
    check(fit.hashes(net) == info["final"], "Different frozen sensor weights")
    return tangent.TangentPath(net.double().eval().requires_grad_(False),run.study.response())


def plan(values: dict, previous: np.ndarray, limit: float) -> tangent.Plan:
    return tangent.Plan(*(torch.from_numpy(a) for a in (values["cls_late"], values["goal_cls_late"],
                         previous, values["nominal"], values["start"], values["path"])), limit)


def compare(actual: np.ndarray, expected: np.ndarray) -> dict:
    """Distinguish exact representation changes, including signed zero, from numeric errors."""
    check(actual.dtype == expected.dtype == np.float32 and actual.shape == expected.shape
          and actual.shape == (len(actual),25,2) and np.isfinite(actual).all()
          and np.isfinite(expected).all(), "Wrong action type or shape")
    different = actual.view(np.uint32) != expected.view(np.uint32)
    return dict(rows=len(actual), different=int(different.any((1,2)).sum()), scalars=int(different.sum()),
                maximum=float(abs(actual.astype(float)-expected).max(initial=0.)),
                actual=digest(actual), expected=digest(expected))


@torch.inference_mode()
def validate(t: tangent.TangentPath, values: dict, previous: np.ndarray, limit: float) -> dict:
    p = plan(values,previous,limit)
    linear = t.linearize(p)
    calibrated = p.actuator(t.motion)
    action = cp.adjust(linear,p.nominal,calibrated,limit)
    errors = {}
    for name, value in {**linear._asdict(), **action._asdict()}.items():
        a,b = value.numpy(), values["ring_"+name]
        check(a.dtype == b.dtype and a.shape == b.shape, "Different "+name+" layout")
        if a.dtype == bool:
            check(np.array_equal(a,b), "Different eligibility "+name)
        else:
            error = float(abs(a-b).max(initial=0.))
            check(error < (1.e-6 if name == "singular" else 1.e-9), "Incorrect "+name+" derivative")
            errors[name] = error
    result = t.decide(p).numpy()
    original.verify_sum(result,values["nominal"],values["nominal"],action.command.numpy(),limit)
    return dict(errors=errors, actuator=compare(calibrated.numpy(),values["adjusted"]),
                plan=compare(result,values["plan_b"]), visible=int(linear.valid.sum()))


def summarize(rows: list[dict]) -> dict:
    check(len(rows) > 0, "Empty diagnosis")
    result = dict(errors={k:max(r["errors"][k] for r in rows) for k in rows[0]["errors"]},
                  visible=sum(r["visible"] for r in rows))
    for name in ("actuator","plan"):
        totals = {k:sum(r[name][k] for r in rows) for k in ("rows","different","scalars")}
        result[name] = dict(totals, maximum=max(r[name]["maximum"] for r in rows))
    return result


def audit(verify: bool) -> None:
    import h5py
    import hdf5plugin  # noqa: F401

    book = read(run.OUT/"receipts.json")
    table = run.observer.frames.groups()
    expected = {k:m for k,m in table.items() if m["panel"] in run.physical.PANELS}
    check(len(expected) == 36 and set(expected) == set(book["cells"])
          and book["design"] == sha(run.OUT/"design.json"), "Changed reference")
    code = versions()
    training = run.study.records(read(run.study.OUT/"training.json")["gpu"])
    devices = {w:model(w,training) for w in TRAIN}
    cells = {}
    with h5py.File(run.study.clips.SOURCE,"r") as archive:
        for key, signature in sorted(book["cells"].items()):
            folder = run.CACHE/key
            t = devices[expected[key]["weight"]]
            case = original.case_receipt(key,signature)
            prior = past(archive,case["origins"],case["call"]["issued"])
            first = fit.retrieve(folder/"initial.npz",case["first"])
            second = case["groups"]["b"]
            later = fit.retrieve(folder/"after_b.npz",second["arrays"])
            slots = later["slots"]
            check(len(slots) and len(second["calls"]) == 2, "No continuation")
            history = first["plan_b"][slots,-5:].copy()
            check(digest(history) == second["calls"][1]["issued"], "Wrong second input")
            cells[key] = dict(initial=validate(t,first,prior,case["limit"]),
                              replan=validate(t,later,history,case["limit"]))
    stats = {k:summarize([v[k] for v in cells.values()]) for k in ("initial","replan")}
    check(stats["initial"]["plan"]["rows"] == 3600 and code == versions(), "Incomplete agreement check")
    result = dict(code=code, arrays={str(k):v.nbytes() for k,v in devices.items()}, stats=stats, cells=cells)
    run.study.clips.save(DESTINATION,result,verify)
    print("Verified analytic plans",len(cells),sum(v["plan"]["rows"] for v in stats.values()),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    audit(cli.parse_args().verify)
