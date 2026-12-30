"""Two prequential channels for old UR5 recordings. No executable robot interface."""
from __future__ import annotations

import gc
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import check, digest, read
from experiments import mqr_jepa_execution_inputs as source
from mqr.jepa import execution_readout as online

fit, sha, receipt, channel = source.fit, source.sha, source.receipt, source.channel
save, tensor = source.prior.save, source.old.tensor
OUT, CACHE = source.OUT, source.CACHE


def design(gpu: str, pilot: bool) -> tuple:
    root, cache = source.folders(pilot)
    inputs = receipt.verified(root/"inputs.json")
    start, stop, weights, views = source.parameters(pilot)
    check(inputs["provenance"] == source.provenance(gpu) and inputs["pilot"] == pilot
          and (inputs["start"],inputs["stop"]) == (start,stop)
          and set(inputs["panels"]) == {f"{v}-s{w}" for v in views for w in weights},
          "Wrong group or incomplete separation")
    files = (Path(__file__),Path(online.__file__),ROOT/"mqr/jepa/compact_recording.py",
             ROOT/"mqr/jepa/motor_memory.py",ROOT/"mqr/jepa/recording_memory.py",
             ROOT/"analysis/mqr_jepa_ur5_execution.py",ROOT/"test_mqr_jepa_ur5_execution.py",
             ROOT/"analysis/mqr_jepa_execution_attribution.md")
    return (dict(gpu=gpu,inputs=sha(root/"inputs.json"),pilot=pilot,policy=list(channel.COMMON+channel.POLICY),
                 vision=list(channel.COMMON+channel.FORECAST+("wrong",)), times=list(online.TIMES),
                 files={str(p.relative_to(ROOT)):sha(p) for p in files}), inputs, root, cache)


def identify(cache: Path, book: dict, i: int) -> tuple:
    def named(j):
        key = str(j)
        return fit.retrieve(cache/"inputs"/f"head-{key}.npz",book[key])
    frozen = named(80)
    live = named(i)
    maps, hashes = {}, {}
    for k,field in channel.HEADS.items():
        w = (frozen if k == "motor_fixed" else live)[field]
        maps[k] = channel.ExecutionMap.from_head(field.split("_")[1],tensor(w))
        hashes[k] = digest(w)
    return maps, hashes


def read_section(cache: Path, label: str, book: dict, batch: str, key: str) -> dict:
    data = fit.retrieve(cache/"inputs"/label/f"{batch}-{key}.npz",book["blocks"][batch][key])
    check(set(data) == source.SECTIONS[key], "Unexpected fields")
    return data


def start_block(cache: Path, label: str, book: dict, batch: str) -> tuple:
    block = read_section(cache,label,book,batch,"prefix")
    return online.Observation(tensor(block["past"]),tensor(block["frames"])), block["starts"]


def signatures(cache: Path, records: dict, verify: bool) -> dict:
    return fit.retain(cache,{k:v.detach().cpu().numpy().copy() for k,v in records.items()},verify)


def snapshot(stream: online.Stream) -> dict:
    heads = dict(stream.actor, **{f"f{h}_{k}":v for h,items in stream.visual.items() for k,v in items.items()})
    check(all(x.learner.rows == stream.rows and x.learner.round == stream.round
              and x.learner.pending is None for x in heads.values()), "Readout used an unmatched batch")
    return {k:{"size":v.nbytes,"coeff":digest(v.learner.coefficients().cpu().numpy())}
            for k,v in heads.items()}


def replay(model, cache: Path, root: Path, inputs: dict, label: str, verify: bool) -> dict:
    book, stats = inputs["panels"][label], tensor(inputs["panels"][label]["stats"])
    support, ids = start_block(cache,label,book,"support")
    u = tensor(read_section(cache,label,book,"support","given")["u"])
    seen = tensor(read_section(cache,label,book,"support","observed")["seen"])
    cap = source.old.threshold(u)
    anchors = torch.as_tensor(source.prior.anchor_indices(len(u),256),device=u.device)
    maps, weights = identify(cache,inputs["heads"],80)
    stream = online.Stream(model,stats,maps,support,u,seen,cap,anchors)
    directory = cache/label
    log = dict(support=signatures(directory/"support.npz",stream.support_rollouts,verify),
               cap=float(cap),weights=weights,rows=len(ids),initial=snapshot(stream),blocks={})
    del stream.support_rollouts
    for step, i in enumerate(range(inputs["start"],inputs["stop"],4)):
        batch = str(i)
        maps, weights = identify(cache,inputs["heads"],80 if inputs["pilot"] else i)
        data, origin = start_block(cache,label,book,batch)
        check(list(np.unique(origin[:,0])) == list(range(i,i+4)), "Missing episode")
        target = tensor(read_section(cache,label,book,batch,"goal")["goal"])
        row = dict(before=stream.rows,weights=weights,batch=step,origins=digest(origin))
        proposed = stream.issue(step,maps,data,target)
        check(set(proposed) == set(channel.COMMON+channel.POLICY), "Missing inverse forecast")
        row["policy"] = signatures(directory/(batch+"-policy.npz"),proposed,verify)
        def seal(stage: str):
            path = root/label/(batch+"-"+stage+".json")
            save(path,row,verify)
            row[stage+"_commit"] = sha(path)
        seal("policy")
        # No actual future operator input was supplied to issue().
        given = tensor(read_section(cache,label,book,batch,"given")["u"])
        f, rollouts = stream.forecast(step,given)
        steps = online.requests(maps,stream.past,given)
        encoded = {**{"past_"+k:v[0] for k,v in stream.past.items()},
                   **{"future_"+k:v for k,v in steps.items()}}
        row["motion"] = signatures(directory/(batch+"-motion.npz"),encoded,verify)
        check(set(f) == {f"f{h}_{k}" for k in channel.COMMON+channel.FORECAST for h in online.TIMES},
              "Missing visual forecast")
        row["real"] = signatures(directory/(batch+"-real.npz"),dict(f,**rollouts),verify)
        seal("real")
        neg = source.old.memory.permute_targets(torch.as_tensor(origin[:,0],device=given.device))
        wrong, trajectory = stream.mismatch(step,neg)
        row["wrong"] = signatures(directory/(batch+"-wrong.npz"),dict(wrong,wrong=trajectory),verify)
        seal("wrong")
        observed = tensor(read_section(cache,label,book,batch,"observed")["seen"])
        check(torch.equal(observed[:,4],target),"Unmatched goal")
        stream.learn(step,observed)
        row["updated"] = snapshot(stream)
        log["blocks"][batch] = row
        print("Submitted ordered execution channels",label,step,flush=True)
    check(stream.rows == len(ids)+sum(len(start_block(cache,label,book,k)[1]) for k in log["blocks"])
          and stream.stage == "ready", "Missing past rows")
    return log


@torch.no_grad()
def submit(args) -> None:
    gpu = fit.bind()
    from sdpa_policy import sdpa_kernel_context

    spec, inputs, root, cache = design(gpu,args.pilot)
    save(root/"design.json",spec,args.verify)
    print("Locked UR5 camera and command alignment",sha(root/"design.json"),flush=True)
    inventory = read(fit.tokens.OUT)["weights"]
    start, stop, weights, views = source.parameters(args.pilot)
    panels = {}
    with sdpa_kernel_context("math"):
        for w in weights:
            model = fit.checkpoint(w,inventory[str(w)])
            before = fit.hashes(model)
            for view in views:
                label = f"{view}-s{w}"
                panels[label] = replay(model,cache,root,inputs,label,args.verify)
                check(before == fit.hashes(model), "Edited E1 policy")
            del model
            gc.collect()
            torch.cuda.empty_cache()
    check(spec == design(gpu,args.pilot)[0],"Changed streams")
    receipt.seal(root/"submitted.json",dict(design=sha(root/"design.json"),panels=panels),args.verify)
    print("Verified UR5 execution streams",len(panels),(stop-start)//4,flush=True)


if __name__ == "__main__":
    submit(source.sensors.earlier.options())
