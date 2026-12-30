"""Replay a hidden camera change in real recordings. Prediction development only."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from analysis.mqr_jepa_real_pusht import VIEWS, retrieve
from experiments import mqr_jepa_real_stream_features as cache
from experiments.mqr_jepa_intact_eval import DEFAULT_HOME, sha256_file, write_json
from mqr.jepa import visual_slots as slots

PROTOCOL = ROOT/"analysis/mqr_jepa_real_stream_admission.md"
OUT = ROOT/"analysis/results/mqr_jepa_v4/route_a/real_stream"
LENGTHS = (16,16,12,12,12,12,12,12)
SWITCH = tuple(map(int,np.cumsum(LENGTHS)[:-1]))
REVISIT = SWITCH[1:]


def load_cache(home: Path, seed: int) -> tuple[dict, dict]:
    pairs, hashes = {}, {}
    for view in VIEWS:
        file = home/cache.CACHE/f"{view}-s{seed}.npz"
        meta = read(file.with_suffix(".json"))
        check(meta["train_seed"]==seed and meta["view"]==view and meta["warm_command_times"]==1650,
              "Cache settings changed")
        check(meta["sources"]=={p.name:sha256_file(p) for p in (
            Path(cache.__file__),cache.PROTOCOL,Path(cache.evidence.__file__))}, "Cache sources changed")
        check(set(meta["input_receipts"])=={"support","validation"} and all(
            h==sha256_file(home/"cache/real-pusht"/f"{p}-{view}-s{seed}.json")
            for p,h in meta["input_receipts"].items()),"Different prefix data")
        with np.load(file, allow_pickle=False) as f:
            data = {k:f[k] for k in f.files}
        check({k:digest(v) for k,v in data.items()}==meta["arrays"], "Different rollout")
        check(np.array_equal(np.unique(data["starts"][:,0]),np.arange(104)), "Held-out episodes")
        hashes[view] = sha256_file(file.with_suffix(".json"))
        pairs[view] = data
    for k in ("frames","starts","statistics"):
        check(np.array_equal(pairs[VIEWS[0]][k],pairs[VIEWS[1]][k]), "Different windows or commands")
    return pairs,hashes


def score(pred: np.ndarray, actual: np.ndarray) -> dict:
    return {"mse":slots.errors(pred,actual[:,[6,8,10]]).tolist(),
            "retrieval":retrieve(pred,actual).mean(0).tolist(),"sha256":digest(pred)}


def collect(stream: dict, start: int) -> list[dict]:
    ids = np.repeat((np.arange(len(LENGTHS))+start)%2, LENGTHS)
    banks = {name:slots.VisualBank(192,name) for name in slots.ORDER}
    banks.update(pooled=slots.VisualBank(192,limit=1), reserved=slots.VisualBank(192,reserve=True))
    reset = banks["joint"].new_slot()
    oracle = [banks["joint"].new_slot() for _ in VIEWS]
    rows = []
    for ep,view in enumerate(ids):
        item = stream[VIEWS[view]]
        where = np.flatnonzero(item["starts"][:,0]==ep)
        check(len(where) and item["starts"][where[0],1]==0 and
              np.all(np.diff(item["starts"][where,1])==25), "First window absent")
        obs = slots.WindowFeatures.from_history(item["z"][where,:6],item["one_step"][where],item["context"][where])
        replay = deepcopy(banks["joint"]) if ep in REVISIT else None
        options = {k:v.submit(obs) for k,v in banks.items()}
        pred, tags = options["joint"]
        before = tags["index"]
        if rows:
            last = rows[-1]["routers"]["joint"]["states"]
            check(tags["before"]==last[before], "Reactivated readout changed before prediction")
        if replay is not None:
            # Do not pass the rest of the episode, including any temporally
            # overlapping windows, to the independent first-window replay.
            j = where[:1]
            single = slots.WindowFeatures.from_history(item["z"][j,:6],item["one_step"][j],item["context"][j])
            check(replay.slots[before].fingerprint()==tags["before"], "Missing old state")
            clear = replay.new_slot().predict(single)
            alone, info = replay.submit(single)
            check(tags==info and all(np.allclose(alone[k],x[:1],rtol=1e-10,atol=1e-10)
                                     for k,x in pred.items()), "Another window affected the first decision")
            check(np.array_equal(clear["selected"],pred["clear"][:1]), "Wrong cleared counterfactual")
        check(all(np.array_equal(v,options["reserved"][0][k]) for k,v in pred.items()),
              "Allocation timing affected forecasts")
        if tags["previous_index"]!=before:
            reset.clear()
        reset_pred = reset.predict(obs)
        oracle_pred = oracle[view].predict(obs)
        outputs = {**pred,"reset_on_switch":reset_pred["selected"],"oracle":oracle_pred["selected"],
                   "original":obs.x[:,:,1], **{k:v[0]["selected"] for k,v in options.items() if k!="joint"}}
        # Every forecast is committed before any read of future visual targets.
        signatures = {name:digest(v) for name,v in outputs.items()}
        actual = item["z"][where].astype(float)
        y = actual[:,[6,8,10]]
        metrics = {name:score(v,actual) for name,v in outputs.items()}
        key = obs.signature("joint")
        routes = {k:{**options[k][1],**bank.observe(y)} for k,bank in banks.items()}
        for field in ("index","before","counts","states","admission","novel","history_enabled"):
            check(routes["reserved"][field]==routes["joint"][field], "Preallocation changed learning")
        reset.update(obs,key,y,reset_pred)
        oracle[view].update(obs,key,y,oracle_pred)
        check(signatures=={k:v["sha256"] for k,v in metrics.items()}==
              {k:digest(v) for k,v in outputs.items()}, "Prediction mutated during scoring or update")
        rows.append({"episode":ep,"camera_for_scoring":int(view),"windows":len(where),
                     "first_only_replay":replay is not None,"scores":metrics,"routers":routes})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home",type=Path,default=DEFAULT_HOME)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    deps = {str(p.relative_to(ROOT)):sha256_file(p) for p in (
        PROTOCOL,Path(slots.__file__),Path(__file__),Path(cache.__file__),cache.PROTOCOL)}
    for seed in TRAIN:
        streams, inputs = load_cache(args.home, seed)
        for side in (0,1):
            dest = args.out/f"first{side}-s{seed}.json"
            rows = collect(streams,side)
            item = {"seed":seed, "first_view":side, "lengths":list(LENGTHS),"inputs":inputs,
                    "scope":"development only, synthetic switches of real recordings",
                    "sources":deps,"per_episode":rows}
            if dest.exists() or args.verify:
                check(read(dest)==item,"Changed replay")
            else:
                write_json(dest,item)
            print(dest.name, "replayed" if args.verify else "saved",flush=True)


if __name__=="__main__":
    main()
