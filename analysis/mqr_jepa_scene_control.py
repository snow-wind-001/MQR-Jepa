"""Rebuild the learned PushT scores, final candidate selections and actual environment returns."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import mqr_jepa_lewm_pusht as original
from analysis import mqr_jepa_scene_content as spatial
from analysis import mqr_jepa_scene_motion as memory
from analysis import mqr_jepa_scene_reader as reader
from analysis.mqr_jepa_erasure_effects import holm
from analysis.mqr_jepa_intact_audit import check, read
from analysis.mqr_jepa_temporal_counts import sha, signed
from experiments import mqr_jepa_scene_control as run

base = run.base


def read_patches(head, features: np.ndarray) -> tuple:
    """Use the separate CPU Torch implementation for the nonlinear foreground readout."""
    if not isinstance(head, run.sc.VisibleHead):
        return spatial.decode(head(features))
    state = {"mean": head.mean, "scale": head.scale}
    for i, layer in enumerate(head.layers):
        state[f"hidden.{i*2}.weight"] = layer.weight.T
        state[f"hidden.{i*2}.bias"] = layer.bias
    return spatial.decode(reader.neural(features, state))


def captured(row: dict, world: dict, net, transform) -> None:
    """Re-encode true goal/current pixels and evaluate the final 300 submitted sequences."""
    i, j = int(row["slot"]), int(row["stage"])
    images = [world["goal"][i], world["cameras"][4, i] if j else world["pixels"][i]]
    embeds = []
    for v, tokens in zip(images, row["features"], strict=True):
        frame = transform(torch.from_numpy(v).permute(2, 0, 1))[None].cuda()
        enc = net.encoder(frame, interpolate_pos_encoding=True).last_hidden_state
        check(np.array_equal(tokens, enc[0, 1:].half().cpu().numpy()), "Different patch tokens")
        embeds.append(net.projector(enc[:, 0]))
    check(np.array_equal(embeds[0].cpu().numpy(), row["goal"]), "Different goal code")
    act = torch.as_tensor(row["commands"], device="cuda:0")
    ctx = dict(pixels=act.new_zeros(1, 300, 1, 1), emb=embeds[1][:, None, None].expand(1, 300, 1, 192))
    path = net.rollout(ctx, act[None])["predicted_emb"][0]
    raw = (path[:, -1]-embeds[0]).square().sum(-1)
    check(np.array_equal(path.cpu().numpy(), row["path"]) and np.array_equal(raw.cpu().numpy(), row["raw"]),
          "Unmodified LeWM output changed")


def scores(row: dict, previous: np.ndarray, scale, head, values: dict, response: list,
           recipe: dict, earlier: tuple | None) -> tuple:
    """Independent double-precision port readout and geometry from the final candidates."""
    poses, mask = read_patches(head, row["features"])
    valid = mask.all()
    check(row["ok"] == valid, "Different spatial validity")
    raw = row["raw"].astype(float)
    if not valid:
        return raw, raw, raw*0., None
    target, initial = poses
    y = np.zeros((300, 2, 9))
    y[:, :, :2] = initial[:4].reshape(2, 2)
    y[:, 1, 4:6] = initial[4:]
    commands = scale.inverse_transform(row["commands"].reshape(-1, 2)).reshape(300, 25, 2).astype(float)
    k, b = response
    r = initial[:2]-target[:2] + k*commands.sum(1)+b*(previous-commands[:, -1])
    distance = np.square(r).sum(1)/8.75**2
    path = row["path"].astype(float)
    revised, state = raw, None
    if recipe["name"] != "pusher":
        geometry = memory.ref.inputs(y, np.tile(previous, (300, 1)), commands, k, b)
        data = dict(geometry=geometry.astype("f"), dz=np.diff(path.astype("f"), axis=1), world=path[:, 1:])
        p, z, h = memory.forward(data, values, recipe["variant"], recipe["mode"])
        elite = row["elites"]
        if row["stage"] == 0 and recipe["online"]:
            state = (path[elite, 0].mean(0), z[elite, -1].mean(0), h[elite, -1].mean(0))
        if recipe["pose"]:
            xy = memory.ref.pair(p[:, -1, :2])*16.
            axis = complex(*initial[4:])
            position = complex(*initial[2:4])+xy*axis
            dist = abs(position-complex(*target[2:4]))**2
            direction = (1.+memory.ref.pair(p[:, -1, 2:]))*axis
            cos = (direction*complex(*target[4:]).conjugate()).real
            distance += dist/8.75**2+(1.-cos.clip(-1., 1.))/(1.-np.cos(np.pi/9.))
        else:
            distance.fill(0.)
        if recipe["code"]:
            end = z[:, -1]
            if recipe["online"] and earlier is not None:
                origin, forecast, remembered = earlier
                current = path[:, 0]
                image_term = memory.normalized(end-current) @ memory.normalized(forecast-origin)
                memory_term = memory.normalized(h[:, -1]) @ memory.normalized(remembered)
                end = end+.25*(image_term+memory_term)[:, None]*(current-forecast)
            revised = np.square(end-row["goal"].astype(float)).sum(1)
    value = (.8*raw+.2*revised)*(1.+np.minimum(distance, 25.))**.125
    return value, revised, distance, state


def elites(row: dict, world: dict, offset: int) -> None:
    stage = str(row["stage"])+"_"
    scores = torch.tensor(row["scores"], device="cuda:0")[None]
    value, best = torch.topk(scores, 30, dim=1, largest=False)
    command = torch.tensor(row["commands"], device="cuda:0")[best]
    history = torch.tensor(row["path"], device="cuda:0")[best[0]].mean(0)
    check(np.array_equal(best[0].cpu().numpy(), row["elites"])
          and value.mean(1).item() == world[stage+"cost"][offset]
          and np.array_equal(command.mean(1)[0].cpu().numpy(), world[stage+"command"][offset])
          and np.array_equal(command.std(1)[0].cpu().numpy(), world[stage+"std"][offset])
          and np.array_equal(history.cpu().numpy(), world[stage+"path"][offset, 1:]),
          "Wrong CEM mean, variance, cost or path")


def audit(world, detail, weights, settings, learner, transform, head, fit, scale, calls) -> dict:
    for k in ("features", "path", "raw", "commands", "scores", "geometry", "revised", "goal"):
        check(np.isfinite(detail[k]).all(), "Invalid final-candidate diagnostics")
    order = [(j, int(slot), i) for j, mask in enumerate(world["alive"][::25])
             for i, slot in enumerate(np.flatnonzero(mask))]
    check(calls == 30*len(order) and all(len(r) == len(order) for r in detail.values()), "Wrong prediction budget")
    peak, past, changed, updates, fallback = np.zeros(3), {}, 0, 0, 0
    for j, (stage, slot, offset) in enumerate(order):
        row = {k: v[j] for k, v in detail.items()}
        check(row["slot"] == slot and row["stage"] == stage, "Misdirected feedback")
        captured(row, world, learner, transform)
        elites(row, world, offset)
        previous = np.zeros(2) if not stage else world["sent"][24, slot].astype(float)
        cost, adjusted, geometric, state = scores(row, previous, scale, head, weights, fit["response"],
                                                 settings, past.get(slot))
        if state is not None:
            past[slot] = state
        if stage and slot in past and row["ok"]:
            updates += 1
        fallback += int(not row["ok"])
        for q, (a, b) in enumerate(zip(("scores", "revised", "geometry"), (cost, adjusted, geometric), strict=True)):
            peak[q] = max(peak[q], np.max(abs(row[a]-b)/(1.+abs(b))))
        untouched = torch.tensor(row["raw"], device="cuda:0")[None].topk(30, largest=False).indices[0]
        changed += int(not np.array_equal(np.sort(row["elites"]), np.sort(untouched.cpu().numpy())))
    check(max(peak) < .002, "Large error rebuilding an independent score "+str(peak))
    return dict(gap=peak.tolist(), ranked=changed, updates=updates, default=fallback, solves=len(order))


def summarize(records: dict, families: np.ndarray) -> dict:
    unique, loc, counts = np.unique(families, return_inverse=True, return_counts=True)
    sample = np.random.default_rng(160991).integers(len(unique), size=(10000, len(unique)))
    stats, contrasts = {}, {}
    full = records["ring"]
    for name, raw in records.items():
        t = np.where(raw["success"], raw["hit"].argmax(0)+1, 0)
        check(len(t) == len(families) and np.array_equal(raw["alive"].sum(0), np.where(t, t, 50)),
              "Early termination mismatch")
        early = (t > 0) & (t <= 25)
        active = raw["alive"]
        stats[name] = dict(success=int((t > 0).sum()), first=t.tolist(), early=int(early.sum()),
                           executed=int(active.sum()), solves=int(active[::25].sum()),
                           outside=int((np.abs(raw["sent"][active]) > 1.).any(1).sum()))
        if name == "ring":
            continue
        change = full["success"].astype(int)-raw["success"].astype(int)
        total = np.bincount(loc, weights=change).astype(int)
        n = min(len(full["sent"]), len(raw["sent"]))
        common = full["alive"][:n] & active[:n]
        modified = (full["sent"][:n] != raw["sent"][:n]).any(-1) & common
        check(((change == 0) | modified.any(0)).all(), "Changed outcome with identical requests")
        boot = total[sample].sum(1)/counts[sample].sum(1)
        contrasts[name] = dict(changed=int(modified.any(0).sum()), first_change=int(modified[:25].any(0).sum()),
                                saved=int((change > 0).sum()), lost=int((change < 0).sum()),
                                delta=float(change.mean()), equal_group=float((total/counts).mean()),
                                p=original.exact(total.tolist()), ci=np.quantile(boot, [.025, .975]).tolist())
    q = holm({k: v["p"] for k, v in contrasts.items()})
    for k in q:
        contrasts[k]["holm"] = q[k]
    if "offline" in contrasts:
        check(contrasts["offline"]["first_change"] == 0, "Feedback before second observation")
    return dict(arms=stats, comparisons=contrasts, families=len(unique))


@torch.inference_mode()
def main() -> None:
    import cv2
    cv2.setNumThreads(1)
    args = run.options()
    upstream, cfg, dataset, scale, spec, weights, head, fit = run.setup(args)
    root, cache = run.paths(args)
    submission = signed(root/"submitted.json")
    check(read(root/"design.json") == spec and submission["design"] == sha(root/"design.json")
          and submission["items"].keys() == spec["rules"].keys(), "Changed source or runs")
    parent, path = run.reference(args.part)
    reference = signed(parent/"submitted.json")["records"]["original"]
    baseworld = run.archive.retrieve(path/"original.npz", reference)
    worlds, records = dict(original=baseworld), {}
    learner = upstream.swm.wm.utils.load_pretrained(cfg.policy).eval().requires_grad_(False).cuda()
    power = torch.ones(25, dtype=torch.float64, device="cuda:0")
    for name, settings in spec["rules"].items():
        source = root/"runs"/(name+".json")
        item = signed(source)
        check(item["name"] == name and item["design"] == submission["design"]
              and sha(source) == submission["items"][name], "Changed submission")
        raw = run.archive.retrieve(cache/(name+".npz"), item["runs"])
        check(np.array_equal(raw["pixels"], baseworld["pixels"]) and np.array_equal(raw["goal"], baseworld["goal"]),
              "World sampling changed")
        file = root/"checks"/(name+".json")
        ready = file.with_suffix(".verified.json") if args.verify else file
        if not (args.resume and ready.exists()):
            original.stages(raw, scale, "original", power, cfg.seed)
            trace = run.archive.retrieve(cache/(name+"-candidates.npz"), item["extra"])
            proof = audit(raw, trace, weights[settings["variant"]], settings, learner,
                          upstream.img_transform(cfg), head, fit, scale, item["calls"])
            del trace
            replay = base.replay_world(upstream, cfg, dataset, spec, original.PhysicalReplay(raw))
            check(all(np.array_equal(v, raw[k]) for k, v in replay.items()), "Different camera or outcome")
            run.seal(file, dict(parent=sha(source), **proof), args.verify)
            print("Checked scene controller", name, flush=True)
        result = signed(file) if args.verify else read(file)
        check(result["parent"] == sha(source), "Stale controller validation")
        records[name] = sha(file)
        worlds[name] = {k: raw[k] for k in ("alive", "sent", "hit", "success")}
    summary = summarize(worlds, np.asarray(spec["groups"]))
    run.seal(root/"audit.json", dict(submitted=sha(root/"submitted.json"), checks=records,
                                    **summary), args.verify)


if __name__ == "__main__":
    main()
