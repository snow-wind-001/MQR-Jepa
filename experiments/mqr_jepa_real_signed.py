"""Construct offline UR5 goal-conditioned plans without access to held future commands."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_real_origins as origins
from analysis import mqr_jepa_real_pusht as prior
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_real_pusht as real
from experiments import mqr_jepa_signed_live as sim
from mqr.jepa import real_signed as model, stream_live as learners
from mqr.jepa.arrival_memory import CommandFit
from mqr.jepa.signed_live import physical_commands
from mqr.jepa.signed_stream import FirstSolve

HOME = e1.DEFAULT_HOME
BASE = real.DEFAULT_RESULTS
CACHE = HOME/"cache/real-signed"
OUTPUT = BASE/"signed_plans.json"
PROTOCOL = ROOT/"analysis/mqr_jepa_real_signed_protocol.md"
LOCK = "f8801bf47046b3c0997d48275a02340fc4b52b84deb26f64d2cecaf01f45b452"
REGIMES = {"validation": (80, 104), "legacy": (104, 122), "original": (122, 136)}
METHODS = (*learners.MODES, "dense", "simulation")


def versions() -> dict:
    paths = (Path(__file__), PROTOCOL, Path(model.__file__), Path(learners.__file__), origins.OUTPUT,
             BASE/"selection.json", sim.fit.OUTPUT, sim.fit.support.FITTED,
             ROOT/"mqr/jepa/temporal_planes.py", ROOT/"mqr/jepa/signed_stream.py",
             ROOT/"mqr/jepa/signed_live.py", ROOT/"mqr/jepa/arrival_memory.py",
             ROOT/"mqr/jepa/signed_control.py", ROOT/"experiments/mqr_jepa_real_pusht.py")
    return {**prior.sources(), **{str(p.relative_to(ROOT)): e1.sha256_file(p) for p in paths}}


def simulation() -> tuple[dict, np.ndarray]:
    a, b = read(sim.fit.OUTPUT), read(sim.fit.support.FITTED)
    check(e1.sha256_file(sim.fit.OUTPUT) == sim.SUPPORT_HASH and
          e1.sha256_file(sim.fit.support.FITTED) == sim.fit.PARENT, "Simulation readout changed")
    scales = [np.array(r["parent"]["scaler"]) for r in b["panels"].values()]
    check(len(scales) == 18 and all(digest(v) == a["action_statistics"] for v in scales), "Simulation scale")
    return a["weights"], scales[0]


def evidence(gpu: str, view: str, weight: int, reference: dict) -> tuple[dict, dict]:
    """Only return fields/dates allowed at decision time, partition negative controls before shuffling."""
    rows = {k: prior.load_checked(HOME, real.DEFAULT_DIR, k, view, weight, gpu, data, LOCK)
            for k, data in reference.items()}
    src = {k: rows["support"][k] for k in ("z", "starts", "statistics", "actions", "raw")}
    live = {}
    for label, (lo, hi) in REGIMES.items():
        data = rows["validation" if label == "validation" else "test"]
        mask = (data["starts"][:, 0] >= lo) & (data["starts"][:, 0] < hi)
        ids = data["starts"][mask]
        check(np.array_equal(np.unique(ids[:, 0]), np.arange(lo, hi)) and
              np.array_equal(data["statistics"], src["statistics"]), "Data split drift")
        # Select on the host: the GPU policy only receives its two official frames and history.
        live[label] = dict(start=data["z"][mask, 5], goal=data["z"][mask, 10],
                           previous=data["actions"][mask, 4].reshape(-1, 5, 2), ids=ids)
    return src, live


def learn(network, src: dict, simulated: np.ndarray) -> tuple[dict, list, np.ndarray]:
    """Use non-overlapping first halves from the support recordings only."""
    device = next(network.parameters()).device
    z = torch.as_tensor(src["z"][:, :6], device=device)
    u = torch.as_tensor(src["actions"][:, :5], device=device)
    y = torch.as_tensor(src["raw"][:, :25], device=device, dtype=torch.float32)
    sigma = float(np.sqrt(np.square(src["statistics"][1]).mean()))
    forecasts = torch.cat([model.imagine_past(network, a[:, 0], b)
                           for a, b in zip(z.split(32), u.split(32), strict=True)])
    ids = src["starts"][:, 0]
    check(np.array_equal(np.unique(ids), np.arange(80))
          and all(np.all(np.diff(src["starts"][ids == j, 1]) == 25) for j in range(80)),
          "Overlapping support actions")
    book = learners.OnlineReadouts()
    dense = CommandFit(.01)
    log = []
    for i in range(20):
        heads = book.begin(i)
        heads["dense"] = dense.coefficients() if dense.count else None
        select = np.flatnonzero(ids//4 == i)
        batch = FirstSolve(z[select, 0], forecasts[select], y[select],
                           torch.arange(len(select), device=device), z[select, 5], sigma)
        dx, target = batch.real()
        errors = {name: float(torch.square((dx@w if w is not None else 0.)-target).sum())
                  for name, w in heads.items()}
        log.append(dict(number=i, windows=len(select), measured=float(target.square().sum()), errors=errors))
        book.complete(i, batch)
        xx = z[select].double().diff(dim=1).flatten(0, 1)
        yy = y[select].double().reshape(-1, 5, 2).sum(1)
        dense.observe(xx, yy)
        dense.observe(dx, target)
    trained = book.begin(20)
    trained["dense"] = dense.coefficients()
    trained["simulation"] = torch.as_tensor(simulated, dtype=torch.float64, device=device)
    check(tuple(trained) == METHODS, "Missing real readout")
    return trained, log, forecasts.cpu().numpy()


def negative(ids: np.ndarray) -> np.ndarray:
    """Choose a target from a different trajectory within the same data split."""
    size = np.unique(ids[:, 0], return_counts=True)[1].max()
    source = np.roll(np.arange(len(ids)), int(size))
    check((ids[:, 0] != ids[source, 0]).all(), "Invalid goal permutation")
    return source


def decide(network, live: dict, stats: np.ndarray, heads: dict) -> dict:
    """Inputs have no hidden state, operator continuation or outcome."""
    device = next(network.parameters()).device
    z, g, p = [torch.as_tensor(live[k], device=device) for k in ("start", "goal", "previous")]
    goal_idx = negative(live["ids"])
    limit = float(np.sqrt(np.square(stats[1]).mean()))
    commands, alternative, adjusted, unlimited = [], [], [], []
    for j in range(0, len(z), 32):
        sl = slice(j, j+32)
        query = model.Query(z[sl], g[sl], p[sl])
        raw = model.actor(network, query).cpu().numpy()
        baseline = torch.as_tensor(physical_commands(raw, stats), device=device)
        wrong = model.actor(network, model.Query(z[sl], g[goal_idx[sl]], p[sl])).cpu().numpy()
        plans, totals = model.proposals(query, baseline, heads, limit)
        check((plans[:, :, :10] == baseline[:, :10]).all() and
              (plans.double()-baseline).norm(dim=3).max() <= limit+1.e-7, "Illegal tail correction")
        commands.append(raw)
        alternative.append(wrong)
        adjusted.append(plans.cpu().numpy())
        unlimited.append(totals.cpu().numpy())
    return dict(ids=live["ids"], nominal=np.concatenate(commands), wrong=np.concatenate(alternative),
                physical=np.concatenate(adjusted, 1), unrestricted=np.concatenate(unlimited, 1))


def save(key: str, values: dict, verify: bool) -> dict:
    path = CACHE/(key+".npz")
    check(all(np.isfinite(v).all() for v in values.values()), "Nonfinite real proposal")
    hashes = {k: digest(v) for k, v in values.items()}
    if verify or path.exists():
        with np.load(path, allow_pickle=False) as old:
            check({k: digest(old[k]) for k in old.files} == hashes, "Real proposals changed")
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **values)
    return hashes


def reference_data() -> dict:
    prior.require_selection(BASE, real.DEFAULT_DIR, LOCK)
    groups = read(origins.OUTPUT)
    check(groups["groups"]["test"] == dict(support=[], validation=[], test=list(range(122, 136))) and
          groups["code"] == e1.sha256_file(Path(origins.__file__)), "Unknown original split")
    return {s: real.inputs(HOME/"real-pusht", s) for s in real.SPLITS}


@torch.no_grad()
def run(verify: bool) -> None:
    gpu = e1.bind_gpu()
    import eval as evaluator
    from sdpa_policy import sdpa_kernel_context

    CACHE.mkdir(parents=True, exist_ok=True)
    versions0 = versions()
    reference = reference_data()
    weights, sim_stats = simulation()
    result = {}
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            name = e1.checkpoint(HOME, "pusht", w)
            net = evaluator.swm.wm.utils.load_pretrained(name).requires_grad_(False).eval().to("cuda:0")
            for view in real.assets.VIEWS:
                src, panels = evidence(gpu, view, w, reference)
                factor = src["statistics"][1]/sim_stats[1]
                sim_head = np.asarray(weights[str(w)]["main"]["coefficients"])*factor
                heads, log, path = learn(net, src, sim_head)
                label = f"{view}-s{w}"
                support = save(label+"-fit", {"forecast": path, **{k: v.cpu().numpy() for k, v in heads.items()}},
                               verify)
                cells = {}
                for key, live in panels.items():
                    decisions = decide(net, live, src["statistics"], heads)
                    cells[key] = save(label+"-"+key, decisions, verify)
                result[label] = dict(fit=support, updates=log, proposals=cells)
                print("Saved offline actions", label, flush=True)
            del net
            gc.collect()
            torch.cuda.empty_cache()
    check(len(result) == 6 and versions0 == versions(), "Missing or altered real controller")
    frames.save(OUTPUT, dict(gpu=gpu, code=versions0, methods=list(METHODS), cells=result), verify)
    print("Checked offline plans", len(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
