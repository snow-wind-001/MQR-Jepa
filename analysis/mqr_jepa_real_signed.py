"""Check offline UR5 plans and score the recorded continuation, not a counterfactual robot rollout."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_stream_live as simulation
from analysis import mqr_jepa_visual_plans as actor
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_intact_guarded import inverse_transform
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_real_signed as plans

OUTPUT = plans.BASE/"signed_results.json"
PRIMARY = "adaptive"


def verified(key: str, hashes: dict) -> dict:
    with np.load(plans.CACHE/(key+".npz"), allow_pickle=False) as f:
        result = {k: f[k] for k in f.files}
    check({k: digest(v) for k, v in result.items()} == hashes, "Changed offline actions")
    return result


def solve(history: list[tuple]) -> np.ndarray:
    """Normal equations in original units with zero columns skipped."""
    x, y = [np.vstack(rows) for rows in zip(*history, strict=True)]
    g = x.T@x
    active = g.diagonal() > 0.
    g += np.diag(.01*g.diagonal())
    w = np.zeros((x.shape[1], 2))
    w[active] = np.linalg.solve(g[np.ix_(active, active)], x[:, active].T@y)
    return w


def support(network, label: str, src: dict, record: dict, simulated: np.ndarray) -> dict:
    """Reconstruct the support forecast and each of the four-episode updates from visible rows."""
    saved = verified(label+"-fit", record["fit"])
    act = src["actions"][:, :5]
    z = src["z"][:, :6]
    device = next(network.parameters()).device
    paths = []
    for i in range(0, len(z), 32):
        commands = torch.tensor(act[i:i+32], device=device)
        state = torch.tensor(z[i:i+32, :1], device=device)
        for j in range(5):
            h = torch.cat((commands[:, :j], torch.zeros_like(commands[:, :1])), dim=1)
            state, _ = network.rollout_one_step(state, commands[:, j], h, 3)
        paths.append(state[:, 1:].cpu().numpy())
    forecast = np.concatenate(paths)
    check(np.array_equal(saved["forecast"], forecast), "Conditional imagination changed")
    check(np.array_equal(saved["simulation"], simulated), "Wrong simulation head")
    sigma = np.sqrt(np.square(src["statistics"][1]).mean())
    history = {k: [] for k in plans.METHODS if k != "simulation"}
    current = {}
    peak = 0.
    check(len(record["updates"]) == 20, "Wrong number of support batches")
    for number, old in enumerate(record["updates"]):
        live = np.flatnonzero(src["starts"][:, 0]//4 == number)
        check(len(live) == old["windows"] and number == old["number"], "Wrong support timing")
        actual = np.diff(z[live].astype(float), axis=1)
        x = np.diff(np.concatenate((z[live, :1], forecast[live]), 1).astype(float), axis=1)
        actions = src["raw"][live, :25].reshape(-1, 5, 5, 2).sum(2)
        h = actual.sum(1)
        y = actions.sum(1)
        check(np.isclose(np.square(y).sum(), old["measured"], rtol=1.e-12), "Unrecognized real command")
        p = simulation.subspace(x, actions, sigma)
        gen = torch.Generator(device="cpu").manual_seed(71171+number)
        signs = 1-2*(torch.randperm(len(x), generator=gen).numpy() % 2)
        for name, bank in history.items():
            prediction = h@current[name] if bank else np.zeros_like(y)
            check(np.isclose(np.square(prediction-y).sum(), old["errors"][name], rtol=1.e-8, atol=1.e-12),
                  "Mismatch in support prediction before update")
            if name == "first" and number:
                continue
            if name == "recent":
                bank.clear()
            if name == "dense":
                bank.append((actual.reshape(-1, h.shape[1]), actions.reshape(-1, 2)))
            elif name != "measured":
                proj = p.get(name, p["adaptive"])
                left, right = proj@x, proj@actions
                if name == "random_sign":
                    right = right*signs[:, None, None]
                bank.append((left.reshape(-1, h.shape[1]), right.reshape(-1, 2)))
            if name != "imagined":
                bank.append((h, y))
            current[name] = solve(bank)
    for name, w in current.items():
        peak = max(peak, float(np.abs(w-saved[name]).max()))
    check(peak < 1.e-8, f"Unreproduced real readout: {peak}")
    return dict(heads={**current, "simulation": simulated}, peak=peak)


def reproduce(network, visible: dict, entry: dict, w: dict, scale: np.ndarray) -> dict:
    """A second Direct recurrence with two fixed images, last five commands, and no future actions."""
    ids, z, goal = (visible[k] for k in ("ids", "start", "goal"))
    prior = visible["previous"].reshape(-1, 1, 10)
    other = plans.negative(ids)
    check(np.array_equal(ids, entry["ids"]) and np.all(ids[:, 0] != ids[other, 0]), "Goal leakage")
    for variant, goals in (("nominal", goal), ("wrong", goal[other])):
        pair = np.zeros((len(ids), 7, z.shape[1]), np.float32)
        pair[:, 0], pair[:, 1] = z, goals
        blocks = np.concatenate([actor.solve(network, pair[i:i+32], prior[i:i+32])[0]
                                 for i in range(0, len(z), 32)])
        check(np.array_equal(blocks, entry[variant]), "Actor changed")
    base = inverse_transform(entry["nominal"], scale)
    old = prior.reshape(-1, 5, 2).copy()
    old *= scale[1]
    old += scale[0]
    command = dict(direct=base, wrong_goal=inverse_transform(entry["wrong"], scale),
                   zero=np.zeros_like(base), repeat=np.tile(old, (1, 5, 1)))
    sigma = np.sqrt(np.square(scale[1]).mean())
    bound, raw_error = 0., 0.
    desired = {}
    for i, name in enumerate(plans.METHODS):
        request = (goal.astype(float)-z)@w[name]
        delta = request-base.astype(float).sum(1)
        amount = delta/np.maximum(15., np.linalg.norm(delta, axis=1, keepdims=True)/sigma)
        adjusted = base.astype(float)
        adjusted[:, 10:] += amount[:, None]
        command[name] = entry["physical"][i]
        desired[name] = entry["unrestricted"][i]
        bound = max(bound, float(np.abs(adjusted-command[name]).max()))
        raw_error = max(raw_error, float(np.abs(request-desired[name]).max()))
        check(np.array_equal(base[:, :10], command[name][:, :10]) and
              np.linalg.norm(command[name].astype(float)-base, axis=2).max() < sigma+1.e-7,
              "Improper correction time or amplitude")
    check(bound < 1.e-7 and raw_error < 1.e-7, "Unreproduced proposed motion")
    return dict(issued=command, unbounded=desired, errors=[bound, raw_error])


def measure(issued: dict, desired: dict, ids: np.ndarray, src: dict, selection: np.ndarray) -> dict:
    """Open the logged continuation only after all simulated control plans have been committed."""
    check(np.array_equal(ids, src["starts"][selection]), "Scoring the wrong episode")
    recorded = src["raw"][selection, 25:50]
    xy = src["score_state"][selection, 10]-src["score_state"][selection, 5]
    target = recorded.sum(1)
    all_plans = {**issued, "operator": recorded}
    totals = {**{k: v.astype(float).sum(1) for k, v in all_plans.items()},
              **{"unbounded_"+k: v for k, v in desired.items()}}
    groups = np.unique(ids[:, 0])
    def avg(x):
        return [float(x[ids[:, 0] == e].mean()) for e in groups]
    result = {}
    for k, a in totals.items():
        cos = (a*target).sum(1)/np.maximum(np.linalg.norm(a, axis=1)*np.linalg.norm(target, axis=1), 1.e-18)
        m = dict(command_mse=avg(np.square(a-target).mean(1)), position_mse=avg(np.square(a-xy).mean(1)),
                 cosine=avg(cos), output_energy=avg(np.square(a).mean(1)))
        if k in all_plans:
            m["step_mse"] = avg(np.square(all_plans[k]-recorded).mean((1, 2)))
        result[k] = m
    return dict(episodes=groups.tolist(), windows=len(ids), methods=result)


def summarize(records: list[dict]) -> dict:
    """Per-episode outcomes, averaging views and model weights before any resampling."""
    check(len(records) in (3, 6) and all(row["episodes"] == records[0]["episodes"] and
          row["windows"] == records[0]["windows"] for row in records), "Unpaired views")
    names = records[0]["methods"]
    table = {}
    for m, metrics in names.items():
        table[m] = {k: np.mean([s["methods"][m][k] for s in records], axis=0) for k in metrics}
    results = {}
    chosen = table[PRIMARY]["command_mse"]
    ids = np.random.default_rng(61237).integers(len(chosen), size=(10000, len(chosen)))
    for m, values in table.items():
        diff = values["command_mse"]-chosen
        gain = diff[ids].mean(1)/table["zero"]["command_mse"][ids].mean(1)
        results[m] = dict(
            **{k: float(x.mean()) for k, x in values.items()},
            relative={k: float(x.mean()/table["zero"][k].mean()) for k, x in values.items() if k.endswith("_mse")},
            lower_than_main=int((diff < 0).sum()),
            main_gain_ci95=np.quantile(gain, [.025,.975]).tolist())
    return dict(episodes=records[0]["episodes"], windows=records[0]["windows"], methods=results)


@torch.no_grad()
def run(verify: bool) -> None:
    gpu = e1.bind_gpu()
    import eval as evaluator
    from sdpa_policy import sdpa_kernel_context

    original = read(plans.OUTPUT)
    check(original["code"] == plans.versions() and original["gpu"] == gpu
          and original["methods"] == list(plans.METHODS), "Different action methods")
    reference = plans.reference_data()
    weights, sim_stats = plans.simulation()
    results, audit = {}, {}
    with sdpa_kernel_context("math"):
        for w in TRAIN:
            name = e1.checkpoint(plans.HOME, "pusht", w)
            net = evaluator.swm.wm.utils.load_pretrained(name).requires_grad_(False).eval().to("cuda:0")
            for view in plans.real.assets.VIEWS:
                label = f"{view}-s{w}"
                src, live = plans.evidence(gpu, view, w, reference)
                factor = src["statistics"][1]/sim_stats[1]
                sim_head = np.asarray(weights[str(w)]["main"]["coefficients"])*factor
                record = original["cells"][label]
                state = support(net, label, src, record, sim_head)
                audit[label] = dict(max_coefficient_error=state["peak"], control={})
                results[label] = {}
                for group, fields in live.items():
                    entry = verified(label+"-"+group, record["proposals"][group])
                    reconstructed = reproduce(net, fields, entry, state["heads"], src["statistics"])
                    audit[label]["control"][group] = reconstructed["errors"]
                    observed = reference["validation" if group == "validation" else "test"]
                    start, end = plans.REGIMES[group]
                    mask = (observed["starts"][:, 0] >= start) & (observed["starts"][:, 0] < end)
                    results[label][group] = measure(reconstructed["issued"], reconstructed["unbounded"],
                                                    entry["ids"], observed, mask)
                print("Checked UR5 goals", label, flush=True)
            del net
            gc.collect()
            torch.cuda.empty_cache()
    table = {}
    for name in ("both", *plans.real.assets.VIEWS):
        cells = [v for k, v in results.items() if name == "both" or k.startswith(name+"-s")]
        table[name] = {label: summarize([v[label] for v in cells]) for label in plans.REGIMES}
    report = dict(scope="offline_recorded_goal_and_command_agreement", code=e1.sha256_file(Path(__file__)),
                  parent=e1.sha256_file(plans.OUTPUT), audit=audit, episodes=results, summary=table,
                  components={p.name: e1.sha256_file(p) for p in (Path(simulation.__file__),
                        Path(simulation.geometry.__file__), Path(actor.__file__))})
    frames.save(OUTPUT, report, verify)
    print("Checked recorded UR5 command agreement", len(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
