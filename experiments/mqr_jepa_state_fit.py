"""Train equally sized orthogonal and gated readers on the verified object windows."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_object_fit as old
from mqr.jepa import state_rotation as sr

OUT, CACHE = old.OUT/"state", old.CACHE/"state"
fit, clips, sha = old.fit, old.clips, old.sha
PROTOCOL = ROOT/"analysis/mqr_jepa_state_rotation_protocol.md"
PRIMARY = "local_ring"
PARAMETERS = 35300


def design() -> dict:
    files = (Path(__file__), Path(sr.__file__), PROTOCOL, ROOT/"test_mqr_jepa_state_rotation.py",
             ROOT/"test_mqr_jepa_state_fit.py", old.OUT/"training_check.json", old.OUT/"training.json")
    recipe = old.design()
    return dict(**{k:v for k,v in recipe.items() if k not in ("code","modes")},
                primary=PRIMARY, modes=list(sr.MODES), parameters=PARAMETERS,
                code={**recipe["code"], **{str(p.relative_to(ROOT)):sha(p) for p in files}})


def build(w: int, mode: str, rms: float, device: str) -> sr.StateRotation:
    check(w in TRAIN and mode in sr.MODES, "Undeclared object network")
    torch.manual_seed(old.SEED+w)
    net = sr.StateRotation(mode,rms).to(device)
    check(sum(p.numel() for p in net.parameters()) == PARAMETERS, "Changed capacity")
    return net


def common(left: dict, right: dict) -> None:
    """No unmatched input, gate, output, or scaling initialization is allowed."""
    check("initial" in left and set(left) == set(right)
          and all(v == right[k] for k,v in left.items() if k != "initial"), "Unmatched initialization")


def train(w: int, mode: str, examples: old.Samples, indices: list, rms: float, anchor: dict,
          verify: bool, pilot: bool) -> dict:
    model = build(w,mode,rms,fit.DEVICE)
    initial = fit.hashes(model)
    common(initial,anchor["initial"])
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001,foreach=False)
    trace = [old.update(model,examples.select(i.to(fit.DEVICE)),optimizer,j==0) for j,i in enumerate(indices)]
    final = fit.hashes(model)
    check(initial["initial"] == final["initial"] and initial["rms"] == final["rms"]
          and all(initial[k] != final[k] for k in ("output.weight","cell.weight_ih","angle.weight")),
          "Inactive recurrence or changed constants")
    result = dict(weight=w,mode=mode,rms=rms,parameters=PARAMETERS,initial=initial,final=final,trace=trace)
    if not pilot:
        if mode == "global_gru":
            check({**result,"mode":"gru"} == anchor, "Original GRU training not reproduced")
        check(fit.retain(CACHE/f"{w}-{mode}.npz",fit.state(model),verify)==final,
              "Fitted weights do not match")
    return result


def records(gpu: str) -> dict:
    receipt = read(OUT/"training.json")
    check(receipt["gpu"] == gpu and receipt["design"] == design()
          and set(receipt["panels"]) == set(map(str,TRAIN))
          and all(set(p["fits"]) == set(sr.MODES) for p in receipt["panels"].values()),
          "Unrecognized or incomplete state-rotation training")
    return receipt


def parameters(w: int, mode: str, receipt: dict) -> tuple:
    check(w in TRAIN and mode in sr.MODES, "Unknown trained reader")
    file = OUT/"fits"/f"{w}-{mode}.json"
    check(receipt["panels"][str(w)]["fits"][mode] == sha(file), "Changed training receipt")
    facts = read(file)
    check(facts["weight"] == w and facts["mode"] == mode and facts["parameters"] == PARAMETERS,
          "Unmatched parameters")
    return facts,fit.retrieve(CACHE/f"{w}-{mode}.npz",facts["final"])


def restore(w: int, mode: str, receipt: dict) -> sr.StateRotation:
    info,params = parameters(w,mode,receipt)
    model = build(w,mode,info["rms"],fit.DEVICE)
    model.load_state_dict({k:torch.from_numpy(v) for k,v in params.items()})
    check(fit.hashes(model) == info["final"], "Changed state-dependent reader")
    return model.eval().requires_grad_(False)


def run(verify: bool, pilot: bool) -> None:
    gpu = fit.bind()
    source = old.tape.inventory()
    baseline = old.records(gpu)
    book = dict(design=design(),gpu=gpu,panels={})
    check(gpu==source["gpu"], "Unexpected training device")
    for w in TRAIN:
        parent = baseline["panels"][str(w)]
        x = old.samples(w,"fit",source,pilot)
        steps = old.batches(x.initial,x.valid,w,pilot)
        mask = x.initial & x.valid.any(1)
        panel = book["panels"][str(w)] = dict(mask=digest(mask.cpu().numpy()),
            batch=digest(torch.cat(steps).numpy()),rms=parent["rms"],fits={})
        if not pilot:
            check(all(panel[k] == parent[k] for k in ("mask","batch","rms")), "Different training samples")
        anchor,_ = old.parameters(w,"gru",baseline)
        # Check the original reference before fitting any new architecture.
        for mode in sorted(sr.MODES,key=lambda k:k!="global_gru"):
            record = train(w,mode,x,steps,panel["rms"],anchor,verify,pilot)
            if not pilot:
                file = OUT/"fits"/f"{w}-{mode}.json"
                clips.save(file,record,verify)
                panel["fits"][mode] = sha(file)
            print("Checked state-conditioned fit",w,mode,flush=True)
        if pilot:
            print("Verified state training pilot",len(sr.MODES),flush=True)
            return
        del x
        gc.collect()
        torch.cuda.empty_cache()
    check(book["design"] == design(), "Experiment input drift")
    clips.save(OUT/"training.json",book,verify)
    print("Verified matched state training",len(TRAIN),len(sr.MODES),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--pilot",action="store_true")
    group.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    run(args.verify,args.pilot)
