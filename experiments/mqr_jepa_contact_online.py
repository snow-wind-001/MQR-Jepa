"""One label per executed B prefix. Submit before revealing the old, live t25 frame."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_contact_tangent as pilot
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_object_control as old
from mqr.jepa import contact_online as online

fit,sha,clips = old.fit, old.sha, old.study.clips
OUT,CACHE = old.OUT/"online",old.CACHE/"online"
PROTOCOL = ROOT/"analysis/mqr_jepa_contact_online_protocol.md"
FACTS = old.OUT/"receipts.json"
PANELS = old.physical.PANELS
PRIMARY = "grow"


def versions() -> dict:
    files = (Path(__file__), PROTOCOL, Path(online.__file__), Path(pilot.__file__),
             ROOT/"analysis/mqr_jepa_contact_online.py", ROOT/"analysis/mqr_jepa_contact_reference.py",
             ROOT/"test_mqr_jepa_contact_online.py", ROOT/"test_mqr_jepa_contact_reference.py",
             ROOT/"test_mqr_jepa_contact_stream.py", FACTS, pilot.DESTINATION, pilot.original.OUT)
    return {**pilot.versions(), **{str(p.relative_to(ROOT)):sha(p) for p in files}}


def schedule(table: dict, book: dict) -> dict:
    """Each stream is a sorted sequence of draws, never mixing source panels or networks."""
    grids = {(w,panel):tuple(sorted((k for k in book if table[k]["weight"]==w and
             table[k]["panel"]==panel),key=lambda k:table[k]["draw"])) for w in TRAIN for panel in PANELS}
    check(sum(map(len,grids.values())) == len(book) == 36 and
          all(len(v) == len({table[k]["draw"] for k in v}) == 6 for v in grids.values()),
          "Nonstandard batch layout")
    return grids


def sources() -> tuple:
    receipts = read(FACTS)
    table = old.observer.frames.groups()
    check(receipts["design"] == sha(old.OUT/"design.json") and
          read(pilot.DESTINATION)["code"] == pilot.versions(),"Changed B controller")
    grids = schedule(table,receipts["cells"])
    issued = {}
    for (w,panel),keys in grids.items():
        origins = []
        for k in keys:
            item = pilot.original.case_receipt(k,receipts["cells"][k])
            check(item["origins"] == old.physical.baseline(k,table[k])["starts"]
                  and len(item["origins"]) == 100,"Different initial slots")
            origins.extend(item["origins"])
        check(panel not in issued or origins == issued[panel],"Unpaired support rows")
        issued[panel] = origins
    check(len({e for group in issued.values() for e,_ in group}) == 1200,"Repeated source")
    return receipts["cells"], grids


def models(w: int, gpu: str) -> dict:
    training = old.study.records(gpu)
    return {k:old.study.restore(w,k,training).double() for k in ("ring","gru")}


def opening(key: str, case: dict, archive, device: str) -> tuple:
    """The only fields passed to the predictor are the six permitted inputs and its own action."""
    before = pilot.past(archive,case["origins"],case["call"]["issued"])
    first = fit.retrieve(old.CACHE/key/"initial.npz",case["first"])
    fields = (first["cls_late"],first["goal_cls_late"],before,first["nominal"],first["start"],first["path"])
    p = online.Plan(*(torch.as_tensor(v,device=device) for v in fields),case["limit"])
    return p,first["plan_b"]


def values(params: dict, p: online.Plan, issued: np.ndarray, motion: online.cp.od.Motion) -> online.Encoding:
    sent = torch.from_numpy(issued).to(p.nominal.device)
    g,dz = online.geometry(p,sent,motion)
    return online.encode(params["ring"],g,dz,params["gru"])


def commit(streams: dict, x: online.Encoding) -> tuple:
    """All variants act on the same already issued trajectory. No label is passed here."""
    proposals = {}
    out = {k:v for k,v in x._asdict().items() if v is not None}
    for name,s in streams.items():
        proposal = proposals[name] = s.submit(x)
        out[name+"_forecast"] = proposal.deployed
        out[name+"_base"] = s.base.weight
        if proposal.candidate is not None:
            out[name+"_second"] = s.candidate.weight
            out[name+"_shadow"] = proposal.candidate
        if name == "double" or (name == "grow" and s.active):
            w = s.snapshot().weight
            out[name+"_masked"] = online.Readout("single",w[:53])(x)
            out[name+"_swapped"] = online.Readout("swap",w)(x)
        elif name == "grow":
            out[name+"_masked"] = out[name+"_swapped"] = proposal.deployed
    return proposals,{k:t.cpu().numpy() for k,t in out.items()}


def arrival(key: str, case: dict, p: online.Plan, issued: np.ndarray) -> tuple:
    """Only the B branch's qualifying image can supervise a B proposal."""
    after = case["groups"]["b"]
    second = fit.retrieve(old.CACHE/key/"after_b.npz",after["arrays"])
    original = fit.retrieve(old.CACHE/key/"object.npz",case["arms"]["object"])
    rows = second["slots"]
    check(np.array_equal(np.flatnonzero(original["stops"]>25),rows)
          and digest(original["sent"][rows,:25]) == digest(issued[rows])
          and digest(issued[rows,-5:]) == after["calls"][1]["issued"],"Not this policy's plan")
    device = p.image.device
    return online.labels(p,torch.as_tensor(rows,device=device),torch.as_tensor(second["cls_late"],device=device))


@torch.no_grad()
def collect(pilot_only: bool, verify: bool) -> None:
    import h5py
    import hdf5plugin  # noqa: F401

    check(not (pilot_only and verify),"Separate pilot and verification")
    gpu = old.base.e1.bind_gpu()
    book,grids = sources()
    outputs = dict(gpu=gpu,code=versions(),methods=list(online.ARMS),cells={})
    motion = old.study.response()
    with h5py.File(clips.SOURCE,"r") as archive:
        for w in TRAIN:
            params = models(w,gpu)
            immutable = [fit.hashes(v) for v in params.values()]
            for panel in PANELS:
                streams = {name:online.Stream(name,fit.DEVICE) for name in online.ARMS}
                for key in grids[w,panel]:
                    case = pilot.original.case_receipt(key,book[key])
                    p,sent = opening(key,case,archive,fit.DEVICE)
                    x = values(params,p,sent,motion)
                    forecasts,arrays = commit(streams,x)
                    # Commit every forecast to disk before accessing the labels.
                    signatures = {} if pilot_only else fit.retain(CACHE/key/"before.npz",arrays,verify)
                    y,valid = arrival(key,case,p,sent)
                    feedback = {k:v.cpu().numpy() for k,v in dict(y=y,valid=valid).items()}
                    labels = {} if pilot_only else fit.retain(CACHE/key/"after.npz",feedback,verify)
                    rows = {name:s.observe(forecasts[name],y,valid) for name,s in streams.items()}
                    outputs["cells"][key] = dict(before=signatures,after=labels,rows=rows,issued=digest(sent))
                    print("Submitted online contact",key,flush=True)
                check(immutable == [fit.hashes(v) for v in params.values()],"Modified frozen backbone")
                if pilot_only:
                    print("Verified online contact pilot",len(streams))
                    return
    check(outputs["code"]==versions(),"Changed online calibration")
    clips.save(OUT/"forecasts.json",outputs,verify)
    print("Verified online contact",len(outputs["cells"]),len(online.ARMS))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot",action="store_true")
    mode.add_argument("--verify",action="store_true")
    options = parser.parse_args()
    collect(options.pilot,options.verify)
