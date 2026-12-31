"""Independently check video exposure, replay all snapshots, and seal predictions."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_video_memory as run

vm = run.vm


def candidates(future: np.ndarray, stats: np.ndarray) -> tuple:
    """Independent Householder matrix on the middle fifteen raw positions."""
    N = len(future)
    all_four, label = run.reflected(future, stats)
    check(np.array_equal(all_four * 65536., np.rint(all_four * 65536.)), "Quantization skipped")
    v = np.sin(np.linspace(0, np.pi, 17)[1:-1])**2
    matrix = np.eye(15) - (2. / (v @ v)) * np.outer(v, v)
    check(abs(matrix.T @ matrix - np.eye(15)).max() < 1.e-14, "Invalid reflection")
    raw = future.reshape(N, 25, 2).astype(float) * stats[1] + stats[0]
    group = np.array([raw.copy() for _ in range(4)])
    for c in range(4):
        for axis in range(2):
            if c & (1 << axis):
                group[c, :, 5:20, axis] = raw[:, 5:20, axis] @ matrix
    energy = (group * group).sum(2)
    check(abs(energy - energy[0]).max() < 1.e-12, "Raw action energy shortcut")
    # Coordinates outside the reflection are already normalized. A needless
    # physical round trip can change ties-to-even at an exact half-grid point.
    standard = np.broadcast_to(future.reshape(N, 25, 2), group.shape).astype(float)
    for c in range(4):
        for axis in range(2):
            if c & (1 << axis):
                q = group[c, :, 5:20, axis]
                standard[c, :, 5:20, axis] = (q - stats[0, axis]) / stats[1, axis]
    grid = (np.rint(standard * 65536.) / 65536.).astype(np.float32)
    rng = np.random.default_rng(491037)
    order = np.array([rng.permutation(4) for _ in range(N)])
    want = grid[order, np.arange(N)[:, None]].reshape(N, 4, 5, 10)
    check(np.array_equal(label, np.where(order == 0)[1]) and np.array_equal(all_four, want)
          and (all_four[:, :, 0] == all_four[:, :1, 0]).all()
          and (all_four[:, :, -1] == all_four[:, :1, -1]).all(), "Changed or mislabeled candidate")
    return all_four, label


def prepared(table: dict, video: dict, control: np.ndarray, w: np.ndarray, original) -> tuple:
    """Normalize adjacent changes by independently fitted support moments."""
    z, p, world = [video[k].astype(float) for k in ("z", "prior", "rollout")]
    obs, cur = np.diff(z[:, :6], axis=1), z[:, 5]
    a, f = table["actions"][:, :5], table["actions"][:, 5:]
    stop = original
    center = cur[:stop].mean(0)

    def moment(x):
        return max(1.e-8, float(np.sqrt(np.mean(np.square(x[:stop].astype(float))))))

    def norm(x, scale=None):
        y = x.astype(float) / (moment(x) if scale is None else scale)
        return y / np.maximum(1., np.sqrt((y*y).mean(-1, keepdims=True)) / 4.)

    def cumulative(u):
        return np.cumsum(u.astype(float).reshape(*u.shape[:-1], 5, 2).sum(-2), axis=-2)

    common = norm(cur - center)
    tokens = np.concatenate([norm(a), norm(obs), norm(p-z[:, 1:6])], -1)
    displacement = world - cur[:, None]
    actual = vm.Context(common, tokens, norm(displacement), np.concatenate([norm(f), norm(cumulative(f))], -1))
    panel = vm.Context(np.repeat(common[:, None], 4, 1), np.repeat(tokens[:, None], 4, 1),
                      norm(w.astype(float) - cur[:, None, None], moment(displacement)),
                      np.concatenate((norm(control, moment(f)),
                                      norm(cumulative(control), moment(cumulative(f)))), -1))
    return actual, panel, moment(z[:, 6:]-cur[:, None])


def inputs_match(prepared, independent) -> float:
    peak = 0.
    for y, ref in zip((prepared.observed, prepared.options), independent[:2], strict=True):
        for a, b in zip(y, ref, strict=True):
            peak = max(peak, float(np.abs(a.cpu().numpy().astype(float)-b).max()))
    check(peak < 1.e-4 and abs(float(prepared.scale.target)-independent[2]) < 1.e-5,
          "Incorrect temporal grouping, standardization or forecast")
    return peak


def replay_model(net, x: vm.Context, intervention: str = "keep") -> torch.Tensor:
    """Recompute the temporal recurrence with explicit pairs and independent indexing."""
    current, events, world, controls = x
    if intervention == "mute_world" or net.arm == "no_world":
        events, world = events.clone(), torch.zeros_like(world)
        events[:, :, 202:] = 0.
    t = net.sensor(events)
    if net.arm == "gru":
        state = t.new_zeros((len(t), 48))
        for k in range(5):
            state = net.write(t[:, k], state)
    elif intervention == "off":
        state = torch.zeros_like(t[:, 0])
    else:
        angles = net.write(t).tanh() / 2.
        if net.arm == "sum":
            state = angles.sum(1)
        else:
            origin = torch.zeros_like(t[:, 0])
            origin[:, 0::2] = np.sqrt(2.)
            h = origin.clone()
            order = [0, 2, 1, 3, 4] if intervention == "swap" else range(5)
            if net.arm == "last" or intervention == "reset":
                order = [4]
            for k in order:
                for layer in range(2):
                    phi = angles[:, k, 24*layer:24*(layer+1)]
                    i = torch.arange(0, 48, 2, device=h.device)
                    if layer and net.arm != "parallel":
                        i = i + 1
                    j = (i + 1) % 48
                    a, b = h[:, i], h[:, j]
                    h[:, i] = a * phi.cos() - b * phi.sin()
                    h[:, j] = a * phi.sin() + b * phi.cos()
            check((h.square().sum(1) - 48.).abs().max() < 5.e-5, "Norm drift")
            state = h - origin
    time = torch.eye(5, device=world.device).repeat(len(world), 1, 1)
    q = net.proposal(torch.cat((world, controls, time), -1))
    saved = torch.cat([net.image(current), t[:, 4], state], 1)
    return net.decoder(torch.cat((saved[:, None].repeat(1, 5, 1), q, state[:, None]*q), -1))


def submitted(folder: Path, cache: Path, meta: dict, view: str, key: str):
    path = folder / view / (key + ".json")
    record = signed(path)
    check(meta["views"][view]["fits"][key] == sha(path)
          and record["design"] == sha(folder / "design.json"), "Changed fit receipt")
    return record, cache / view / key


def verify_fit(row: dict, cache: Path, data, episode: np.ndarray, pilot: int) -> dict:
    arm, seed = row["arm"], row["seed"]
    net = vm.Predictor(arm).eval().requires_grad_(False).to("cuda:0")
    check(row["parameters"] == sum(p.numel() for p in net.parameters()), "Size changed")
    training = run.archive.retrieve(cache / "training.npz", row["updates"])
    indices = run.schedule(episode, seed, pilot)
    check(row["schedule"] == [digest(x) for x in indices]
          and len(training) == len(row["batches"]) + 1 == len(indices), "Different sampling budget")
    initial = 4 if pilot else 80
    check(np.all(episode[indices[0]] < initial), "Pretraining saw future labels")
    previous, frozen, total = None, None, 0
    for k, item in enumerate(row["batches"]):
        n, m = item["first"], item["stop"]
        valid = np.flatnonzero(episode // 4 == initial // 4 + k)
        chosen = indices[k+1]
        check(np.array_equal(valid, np.arange(n, m)) and np.all(chosen[:, 32:] < n)
              and np.all((chosen[:, :32] >= n) & (chosen[:, :32] < m)),
              "Window reused before prediction")
        for i in (k, k+1):
            tr = training[str(i)]
            check(tr.shape == (len(indices[i]), 2) and np.isfinite(tr).all(), "Incomplete update")
        parent = cache / str(k)
        weights = run.archive.retrieve(parent / "before.npz", item["weights"])
        check(item["weights"] != previous, "No online learning occurred")
        previous = item["weights"]
        net.load_state_dict({name: torch.from_numpy(v) for name, v in weights.items()}, strict=True)
        if not k:
            import copy
            frozen = copy.deepcopy(net)
        predictions = run.archive.retrieve(parent / "predictions.npz", item["outputs"])
        a = data.observed.subset(slice(n, m))
        b = vm.Context(*(v[n:m].flatten(0, 1) for v in data.options))
        names = (arm,) if arm != "ring" else ("ring", "fixed") + vm.INTERVENTIONS
        check(set(predictions) == {i+s for i in names for s in ("", "_choices")}, "Missing method")
        for name in names:
            observer = frozen if name == "fixed" else net
            mode = name if name in vm.INTERVENTIONS else "keep"
            out = replay_model(observer, a, mode) * data.scale.target
            opt = replay_model(observer, b, mode)[:, -1] * data.scale.target
            check(np.array_equal(out.cpu().numpy(), predictions[name])
                  and np.array_equal(opt.view(m-n, 4, 192).cpu().numpy(), predictions[name+"_choices"]),
                  "Predictions do not match weights")
            total += len(out)
        if not k and arm == "ring":
            for suffix in ("", "_choices"):
                check(np.array_equal(predictions["fixed"+suffix], predictions["ring"+suffix]),
                      "Pre-update predictions disagree")
    run.archive.retrieve(cache / "final.npz", row["final"])
    check(previous != row["final"], "Final update skipped")
    return dict(examples=total, parameters=row["parameters"], steps=sum(map(len, indices)),
                final_rows=len(episode), planned=len(row["batches"]))


@torch.inference_mode()
def main() -> None:
    from stable_worldmodel.wm.utils import load_pretrained
    args = run.options()
    gpu = run.source.visual.setup()
    cfg, table, videos = run.inputs(args.pilot, gpu)
    folder, cache = run.paths(args.pilot)
    submission = signed(folder / "submitted.json")
    check(cfg == read(folder / "design.json") and submission["design"] == sha(folder / "design.json"),
          "Altered model or protocol")
    net = load_pretrained(str(run.source.WEIGHTS / "weights.pt")).eval().requires_grad_(False).to("cuda:0")
    options, label = candidates(table["actions"][:, 5:], table["statistics"])
    ep = table["starts"][:, 0]
    first = int((ep < (4 if args.pilot else 80)).sum())
    reports = {}
    for view in cfg["views"]:
        video = videos[view]
        roll = run.archive.retrieve(cache / view / "candidates.npz",
                                    submission["views"][view]["candidate"])["rollout"]
        for i in range(0, len(ep), 128):
            s = slice(i, i+128)
            past = torch.as_tensor(video["z"][s, 3:6].copy(), device="cuda:0")
            for j in range(4):
                step = np.concatenate((table["actions"][s, 3:5], options[s, j]), 1)
                info = {"pixels": past.new_zeros((len(past), 1, 3, 1)), "emb": past[:, None]}
                u = torch.as_tensor(step, device="cuda:0")
                y = net.rollout(info, u[:, None])["predicted_emb"][:, 0, 3:]
                check(np.array_equal(y.cpu().numpy(), roll[s, j]), "Wrong or reused world rollout")
        data = run.prepare(net, video, table, args.pilot)
        error = inputs_match(data, prepared(table, video, options, roll, first))
        check(np.array_equal(data.rollout.cpu().numpy(), roll), "Stale candidate forecasts")
        fits = {}
        for seed in cfg["seeds"]:
            for arm in vm.ARMS:
                key = f"{seed}-{arm}"
                row, prefix = submitted(folder, cache, submission, view, key)
                check(row["seed"] == seed and row["arm"] == arm, "Different model")
                fits[key] = verify_fit(row, prefix, data, ep, args.pilot)
            print("Replayed video memory", view, seed, flush=True)
        reports[view] = dict(peak=error, checks=fits)
    run.seal(folder / "audit.json", dict(submitted=sha(folder / "submitted.json"),
              options=digest(options), label=digest(label), reports=reports), args.verify)


if __name__ == "__main__":
    main()
