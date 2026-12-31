"""Submit and physically replay the registered, residual-only Reacher corrections."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_coast_confirmation as audit
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_coast_holdout as holdout

control = audit.physics.run
observer = control.observer
model = observer.model
src, sha = holdout.src, holdout.sha


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("observer", "controls"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--practice", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    check(1 <= args.workers <= 12, "Invalid replay concurrency")
    return args


def setup(practice: bool) -> tuple:
    folder, cache = holdout.paths(practice)
    cfg = holdout.configuration(practice)
    cameras = holdout.receipt(folder / "views", cfg, True)
    files = (Path(__file__), Path(audit.__file__), ROOT / "test_mqr_jepa_coast_confirmation.py")
    sources = {}
    jobs = {}
    for version in ("e1", "e5"):
        directory = folder / version
        spec = read(directory / "design.json")
        original = read(src.BASE / version / "design.json")
        check(spec["version"] == version and spec["weights"] == cfg["weights"]
              and spec["practice"] == practice and spec["runtime"] == original
              and spec["inputs"] == sha(folder / "views/design.json")
              and spec["audit"] == sha(folder / "views/audit.json"), "Changed Direct controls")
        book = holdout.receipt(directory, spec, True)
        sources[version] = sha(directory / "audit.json")
        for i, (key, origins) in enumerate(sorted(cfg["origins"].items())):
            jobs[f"{version}-{key}"] = (
                version, key, cfg["weights"][key], src.BATCH*i, cache / version, book["batches"][key],
                origins, cache / "views" / key, cameras["batches"][key]["rgb"])
    dev = read(src.BASE / "observer/design.json")
    check(dev["methods"] == list(model.METHODS) and all(sha(ROOT / k) == h for k, h in dev["files"].items())
          and sha(src.BASE / "observer/audit.json") == read(src.BASE / "commands/design.json")["verified"]
          and src.signed(src.BASE / "observer/submitted.json")["design"] == sha(src.BASE / "observer/design.json"),
          "Original observer changed")
    spec = dict(practice=practice, sources=sources, observer=sha(src.BASE / "observer/design.json"),
                files={str(p.relative_to(ROOT)): sha(p) for p in files}, arms=audit.ARMS, gpu=dev["gpu"],
                law="residual", draws=10000, seed=819103, protocol=sha(holdout.PROTOCOL))
    return spec, cfg, jobs


@torch.inference_mode()
def predict(x: dict, device: str) -> dict:
    """Extend the frozen controls by substituting only intermediate forecasts or past commands."""
    out = observer.estimate(x, ("residual",), device)
    if not len(x["queue"]):
        for k in ("knots", "full", "recent", "energy", "plans"):
            axis = 2 if k == "plans" else 1
            out[k] = np.take(out[k], [*range(len(model.METHODS)), 0, 0], axis=axis)
        return out

    def tensor(value: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.copy(value), device=device)

    start, end, nominal, past, u = (tensor(x[k]) for k in ("start", "measured", "normalized", "previous", "first"))
    r = torch.arange(1, 5, dtype=torch.float64, device=device)[None, :, None]
    straight = ((5-r)*start[:, None].double()+r*end[:, None].double())/5
    path = model.Path(start, torch.cat((straight.to(start), end[:, None]), dim=1), nominal)
    linear = model.smooth(path, end, tensor(out["bend"]), "ring")
    reverse = torch.cat((u[:, :20].flip(1), u[:, 20:]), dim=1)
    for nodes, commands in ((linear, u), (tensor(out["knots"][:, 0]), reverse)):
        momentum = model.propagate(nodes, past, commands, "ring")
        q = model.revise(x["queue"], momentum, out["valid"], "residual")
        for key, v in (("knots", nodes), ("full", momentum.full), ("recent", momentum.recent),
                       ("energy", momentum.energy_error)):
            out[key] = np.concatenate((out[key], v.cpu().numpy()[:, None]), axis=1)
        out["plans"] = np.concatenate((out["plans"], q[:, None, None]), axis=2)
    return out


def observe(args: argparse.Namespace) -> None:
    gpu = holdout.paper.device()
    root, cache = holdout.paths(args.practice)
    out = root / "observer"
    spec, _, jobs = setup(args.practice)
    check(spec["gpu"] == gpu, "Mismatched physical GPU")
    src.seal(out / "design.json", spec, False)
    if args.audit:
        submission = src.signed(out / "submitted.json")
        check(submission["design"] == sha(out / "design.json") and submission["cells"].keys() == jobs.keys(),
              "Different set of predictions")
    cells = {}
    for label, job in jobs.items():
        _, key, w, _, loc, batch, starts, view, signature = job
        fields = ("initial", "current", "slots", "nominal", "history", "command", "queue", "observed")
        obs = src.load(loc / "visible" / key, {k: batch["policy"][k] for k in fields})
        x0 = src.load(view, {"rgb": signature})["rgb"]
        ref = dict(weight=w, origins=digest(np.asarray(starts)), slots=digest(obs["slots"]))
        location = cache / "observer" / label
        if not args.audit:
            x = observer.visible_inputs(obs, x0)
            estimates = predict(x, "cuda:0")
            cells[label] = dict(**ref, inputs={a: digest(b) for a, b in x.items()},
                                arrays=src.put(location, estimates, args.verify))
        else:
            item = submission["cells"][label]
            check(all(item[k] == v for k, v in ref.items()), "Reordered estimates")
            estimates = src.load(location, item["arrays"])
            cells[label] = audit.verify_estimate(obs, x0, estimates, item["inputs"])
        print("Checked residual corrections", label, flush=True)
    check(setup(args.practice)[0] == spec, "Changed estimator")
    if args.audit:
        src.seal(out / "audit.json", dict(source=sha(out / "submitted.json"), cells=cells), args.verify)
    else:
        src.seal(out / "submitted.json", dict(design=sha(out / "design.json"), cells=cells), args.verify)


def cases(practice: bool) -> tuple:
    root, cache = holdout.paths(practice)
    folder = root / "observer"
    spec, cfg, jobs = setup(practice)
    book, review = (src.signed(folder / f"{k}.json") for k in ("submitted", "audit"))
    check(read(folder / "design.json") == spec and book["design"] == sha(folder / "design.json")
          and review["source"] == sha(folder / "submitted.json")
          and book["cells"].keys() == review["cells"].keys() == jobs.keys(), "Unverified observations")
    rows = {}
    for label, job in jobs.items():
        plans = book["cells"][label]
        check(plans["arrays"]["plans"] == review["cells"][label]["requests"],
              "Unverified command sequence")
        rows[label] = (job, cache / "observer" / label, plans)
    return dict(**spec, plans=sha(folder / "audit.json")), cfg, rows


def execute(args: argparse.Namespace) -> None:
    folder, cache = (path / "controls" for path in holdout.paths(args.practice))
    spec, cfg, rows = cases(args.practice)
    src.seal(folder / "design.json", spec, False)
    if not args.audit:
        cells = control.mapped(args, control.replay, [(item, cache, args.verify) for item in rows.values()])
        check(cases(args.practice)[0] == spec and cells.keys() == rows.keys(), "Incomplete control submission")
        src.seal(folder / "submitted.json", dict(design=sha(folder / "design.json"), cells=cells), args.verify)
        return
    book = src.signed(folder / "submitted.json")
    check(book["design"] == sha(folder / "design.json") and book["cells"].keys() == rows.keys(),
          "Changed control plan")
    cells = control.mapped(args, audit.physics.rebuild,
                           [(item, cache, book["cells"][k], audit.ARMS) for k, item in rows.items()])
    check(cases(args.practice)[0] == spec and cells.keys() == rows.keys(), "Incomplete control audit")
    result = audit.score(cells, cfg)
    src.seal(folder / "effects.json", dict(source=sha(folder / "submitted.json"), summary=result, cells=cells),
             args.verify)
    print("Verified residual-only physical controls", len(cells))


if __name__ == "__main__":
    flags = options()
    (observe if flags.stage == "observer" else execute)(flags)
