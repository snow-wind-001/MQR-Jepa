"""Audit moving-frame predictions and measure the content retained by each recurrence."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis import mqr_jepa_object_content as content
from analysis import mqr_jepa_object_predictions as scoring
from analysis import mqr_jepa_state_reference as ref
from analysis.mqr_jepa_intact_audit import TRAIN, check, read
from analysis.mqr_jepa_observer_reference import match
from analysis.mqr_jepa_predictor_content import contrast
from experiments import mqr_jepa_state_predictions as study

old, trained, sha = study.old, study.trained, study.sha
PRIMARY = study.PRIMARY
OUT = study.OUT/"scores.json"


def verify_submission(stored: dict, x: dict, parameters: dict) -> tuple:
    """Check every pose, code, and hidden coordinate, not only aggregate errors."""
    names = ("pose","states","code")
    good = scoring.ref.valid(x["initial"])
    check(set(stored)=={"valid"}|{k+"_"+v for k in study.MODES for v in names}
          and stored["valid"].dtype==np.bool_ and np.array_equal(good,stored["valid"]),
          "Incomplete hypotheses or observations")
    dz = x["increments"]
    check(len(dz)>=10 and len(dz)%5==0,"Wrong number of episodes")
    shifted = np.concatenate((dz[-5:],dz[:-5]))
    estimates,checks = {},{}
    for k,(mode,method) in study.MODES.items():
        imagined = shifted if method=="wrong" else dz
        expected = ref.forward(parameters[mode],mode,x["geometry"],imagined,
                               "keep" if method=="wrong" else method)
        entry = checks[k] = {v:match(stored[k+"_"+v],a,1.e-4) for v,a in zip(names,expected,strict=True)}
        pose = estimates[k] = stored[k+"_pose"].astype(float)
        if not mode.endswith(("_sum","_gru")):
            norms = np.linalg.norm(stored[k+"_states"].astype(float),axis=-1)
            entry["norm"] = float(np.abs(norms-np.linalg.norm(parameters[mode]["initial"].astype(float))).max())
            check(entry["norm"]<1.e-5,"Rotation drift")
        if not mode.startswith("global"):
            entry["radius"] = float(np.abs(np.abs(1.+ref.pair(pose[...,2:]))-1.).max())
            check(entry["radius"]<1.e-6,"Non-unit pose")
    for mode in ("local_ring","global_ring"):
        check(np.array_equal(estimates[mode][:,:2],estimates[mode+"_swap"][:,:2])
              and np.array_equal(stored[mode+"_code"][:,:3],stored[mode+"_swap_code"][:,:3])
              and np.array_equal(estimates[mode][:,:1],estimates[mode+"_reset"][:,:1]),
              "Premature history intervention")
    estimates["stationary"] = np.zeros_like(estimates[PRIMARY])
    return estimates,checks


def comparisons(blocks: list) -> dict:
    """Primary minus controls, then the extra change due to moving coordinates."""
    check(len(blocks)==3,"Incomplete matched panel")
    result = {}
    for group in ("all","moving"):
        entries = result[group] = {}
        for mode in (*study.MODES,"stationary","interaction"):
            if mode==PRIMARY:
                continue
            record = entries[mode] = {}
            for metric in ("mse","px","yaw","retrieval"):
                changes = []
                for trial in blocks:
                    measures = trial[group]
                    diff = measures[PRIMARY][metric]-measures[mode if mode!="interaction" else "global_ring"][metric]
                    if mode=="interaction":
                        diff = diff-(measures["local_gru"][metric]-measures["global_gru"][metric])
                    changes.append(diff[:,-1])
                diff = np.stack(changes)
                mask = np.isfinite(diff).all(0)
                record[metric] = contrast(diff[:,mask]) if mask.any() else None
    return result


def content_pairing(panels: dict) -> dict:
    """Map the registered primary to the label used by the old paired statistic."""
    renamed = {}
    for w,panel in panels.items():
        record = renamed[w] = {}
        for t,case in panel.items():
            info = record[t] = {}
            for group in ("all","moving"):
                values = dict(case[group]["methods"])
                values["ring"] = values.pop(PRIMARY)
                info[group] = dict(methods=values)
    return content.comparisons(renamed)


def audit(verify: bool) -> None:
    source,_,masks,raw = scoring.inventory()
    fit = trained.records(source["gpu"])
    predictions = study.OUT/"predictions.json"
    evidence = read(predictions)
    check(evidence["design"]==study.design() and evidence["gpu"]==source["gpu"]
          and set(evidence["records"])==set(map(str,TRAIN))
          and all(set(v)==set(scoring.VIEWS) for v in evidence["records"].values()),"Unexpected submissions")
    result = dict(submission=sha(predictions),weights={},comparisons={},content={})
    coeff = old.motion.inputs()["coefficients"]["boundary"]
    origin = read(old.OUT/"scores.json")
    historical = read(old.OUT/"content.json")
    check(origin["inputs"]==sha(old.OUT/"predictions.json") and raw["design"]==study.common.design(),
          "Unverified reference predictions")
    sources = {v:[] for v in scoring.VIEWS}
    for w in TRAIN:
        networks = {mode:trained.parameters(w,mode,fit)[1] for mode in study.sr.MODES}
        arrays = old.episode_arrays(w,"evaluation",source)
        row = result["weights"][str(w)] = {}
        for view in scoring.VIEWS:
            initial = scoring.replacements(w,masks["checked"]) if view=="decoded" else None
            x = scoring.ref.assemble(*arrays,coeff,initial)
            saved = trained.fit.retrieve(study.path(w,view),evidence["records"][str(w)][view])
            values,checks = verify_submission(saved,x,networks)
            if view=="decoded":
                values = {k:scoring.ref.recenter(v,x["initial"],x["teacher"]) for k,v in values.items()}
            else:
                full = dict(values,truth=x["truth"])
                result["content"][str(w)] = {str(t+1):content.panel(x,full,t) for t in content.STEPS}
                for t,r in result["content"][str(w)].items():
                    before = historical["weights"][str(w)][t]
                    check(r["partners"]==before["partners"] and all(
                        r[g]["methods"]["global_gru"]==before[g]["methods"]["gru"] for g in ("moving","all")),
                        "Different peer matching")
            ok = x["valid"] & saved["valid"][:,None]
            table,rows = scoring.summary(values,x["truth"],ok)
            sources[view].append(rows)
            baseline = origin["weights"][str(w)][view]["summary"]
            check(all(table[g]["methods"]["global_gru"]==baseline[g]["methods"]["gru"]
                      for g in ("all","moving")), "Different GRU scoring")
            row[view] = dict(agreement=checks,coverage=ok.sum(0).tolist(),summary=table)
            print("Reconstructed moving-frame submissions",w,view,flush=True)
    for v in scoring.VIEWS:
        result["comparisons"][v] = comparisons(sources[v])
    result["content_differences"] = content_pairing(result["content"])
    check(evidence["design"]==study.design() and sha(predictions)==result["submission"],"Input drift")
    trained.clips.save(OUT,result,verify)
    print("Verified state diagnostics",len(TRAIN),len(study.MODES),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    audit(cli.parse_args().verify)
