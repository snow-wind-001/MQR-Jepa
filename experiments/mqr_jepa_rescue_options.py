"""Submit paired PushT commands before collecting any new outcome labels."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, read
from experiments import mqr_jepa_intact_eval as e1
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc
from experiments import mqr_jepa_signed_control as prior
from mqr.jepa import rescue_options as options, signed_live

PROTOCOL = ROOT/"analysis/mqr_jepa_rescue_protocol.md"
OUT = frames.DEV/"pusht-rescue"
OUTPUT = OUT/"options.json"
CACHE = enc.HOME/"cache/pusht-rescue"
FITS = ("full", "split")


def versions() -> dict:
    files = (Path(__file__), PROTOCOL, Path(options.__file__), Path(signed_live.__file__),
             Path(prior.__file__), Path(prior.regression.__file__), prior.regression.OUTPUT,
             Path(enc.__file__), enc.OUTPUT, ROOT/"analysis/mqr_jepa_intact_guarded.py")
    return {str(p.relative_to(ROOT)): e1.sha256_file(p) for p in files}


def source_keys(meta: dict, weight: int) -> list[str]:
    keys = [k for k, r in meta.items() if r["weight"] == weight and r["panel"] == "source"]
    check(len(keys) == len({meta[k]["draw"] for k in keys}) == 6, "Incomplete support panel")
    return sorted(keys, key=lambda k: meta[k]["draw"])


def inputs() -> tuple[dict, dict]:
    meta, signature = prior.regression.prior.inputs()
    report = read(prior.regression.OUTPUT)
    check(report["code"] == prior.regression.versions() and report["fork"]
          and signature == read(prior.regression.prior.OUTPUT)["inputs"], "Wrong action mapping")
    heads = {}
    for w in TRAIN:
        keys = source_keys(meta, w)
        heads[w] = {}
        for fit, n in zip(FITS, (6, 3), strict=True):
            key = keys[n-1]
            state = report["records"][key]["state"]["main"]
            check(state["n"] == sum(report["records"][k]["pairs"] for k in keys[:n])
                  and (n < 6 or state == report["heads"][str(w)]["main"]), "Wrong support prefix")
            heads[w][fit] = dict(keys=keys[:n], rows=state["n"], coefficients=state["coefficients"])
    return meta, heads


def allowed(key: str, m: dict, fit: str, heads: dict) -> bool:
    return fit == "full" or key not in heads[m["weight"]]["split"]["keys"]


def load(fit: str, key: str, hashes: dict) -> dict:
    with np.load(CACHE/fit/(key+".npz"), allow_pickle=False) as f:
        data = {name: f[name] for name in f.files}
    check({k: digest(v) for k, v in data.items()} == hashes, "Rescue option drift")
    return data


def submit(verify: bool) -> None:
    code = versions()
    meta, heads = inputs()
    records = {fit: {} for fit in FITS}
    for fit in FITS:
        (CACHE/fit).mkdir(parents=True, exist_ok=True)
    for key, m in sorted(meta.items()):
        data = enc.load(key, m)
        slots, issued = prior.before(key, data, m)
        scaler = np.asarray(m["scaler"])
        for fit in FITS:
            if not allowed(key, m, fit, heads):
                continue
            w = np.array(heads[m["weight"]][fit]["coefficients"])
            values = options.proposals(data["start"][100:], data["goal"][100:], data["path"][100:, -1],
                                       data["commands"][100:], scaler, w)
            actions = values["physical"]
            check(np.array_equal(actions[0], issued[100:]) and np.isfinite(actions).all()
                  and actions.shape == (len(options.ARMS), len(slots), 25, 2)
                  and values["roundtrip"].max() < 1.e-6, "Broken Direct or round trip")
            for i, tail in enumerate(options.TAILS[1:], start=1):
                check(np.array_equal(actions[i, :, :-tail], actions[0, :, :-tail])
                      and np.linalg.norm(actions[i].astype(float)-actions[0], axis=2).max()
                      < np.sqrt(np.square(scaler[1]).mean())+1.e-6, "Unbounded revision")
            values.update(slots=slots, prefix=issued[slots])
            hashes = {k: digest(v) for k, v in values.items()}
            file = CACHE/fit/(key+".npz")
            if verify or file.exists():
                load(fit, key, hashes)
            else:
                with file.open("xb") as f:
                    np.savez_compressed(f, **values)
            records[fit][key] = dict(panel=m["panel"], weight=m["weight"], draw=m["draw"],
                                     arrays=hashes, replanned=len(slots))
    check([len(records[k]) for k in FITS] == [54, 45] and code == versions(), "Incomplete submission")
    frames.save(OUTPUT, dict(code=code, heads={str(k): v for k, v in heads.items()}, arms=list(options.ARMS),
                             menu=list(options.OPTIONS), panels=records), verify)
    print("Checked rescue menus", sum(map(len, records.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    submit(parser.parse_args().verify)
