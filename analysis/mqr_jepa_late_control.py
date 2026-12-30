"""Common paired re-execution for precommitted PushT second-plan ablations."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from analysis import mqr_jepa_actor_control as physical
from analysis.mqr_jepa_intact_audit import TRAIN, check, digest, executed, paired, read
from analysis.mqr_jepa_intact_recovery import initial_states
from experiments import mqr_jepa_pusht_arrivals as frames
from experiments import mqr_jepa_pusht_latents as enc


def replay(plans, earliest: dict[str, int], bases: tuple[str, ...], workers: int) -> dict:
    """Evaluate all paired plans strictly after independent reconstruction of the commands."""
    receipt = read(plans.OUTPUT)
    arms = tuple(earliest)
    check(receipt["code"] == plans.versions() and receipt["arms"] == list(arms)
          and arms[0] == "frozen" and 1 <= workers <= 12 and len(receipt["panels"]) == 36,
          "Incomplete inputs")
    raw = read(enc.FRAMES)
    check(raw["inputs"] == frames.groups(), "Changed nominal commands")
    rows, evidence = [], {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for key, record in sorted(receipt["panels"].items()):
            table = plans.load(key, record["arrays"])
            folder = frames.DEV/frames.PANELS[record["panel"]][0]
            direct, identity = (read(folder/f"{key}-{m}.json") for m in ("direct", "identity"))
            paired(direct, identity)
            check(record["weight"] == direct["train_seed"] and record["draw"] == direct["eval_seed"]
                  and table["slots"].tolist() == direct["trace"]["solver_calls"][1]["slots"]
                  and direct["split"] == "dev" and direct["task"] == "pusht"
                  and direct["actuator"] == "nominal" and direct["n_eval"] == 100, "Unmatched tasks")
            sent = executed(direct)
            initial = initial_states(direct, enc.HOME)
            records, payloads = [], []
            for i, (source, start) in enumerate(direct["starts"]):
                success = bool(direct["episode_successes"][i])
                steps = direct["trace"]["live_steps"][i]
                records.append(dict(source=source, start=start, slot=i, steps=steps, direct=success,
                                    weight=record["weight"], draw=record["draw"], panel=record["panel"]))
                if steps <= 25:
                    check(success, "Invalid early stop")
                    continue
                j = len(payloads)
                actual = table["physical"][:, j]
                check(i == table["slots"][j] and np.array_equal(sent[25:steps, i], actual[0, :steps-25]),
                      "Changed executed plan")
                for name, path in zip(arms, actual, strict=True):
                    limit = earliest[name]-26
                    check(0 <= limit <= 25 and np.array_equal(path[:limit], actual[0, :limit]),
                          "Premature revision")
                payloads.append((initial[i], record["draw"]+i, sent[:25, i], actual, success, steps, arms, 26))
            check(len(records) == 100 and len(payloads) == record["replanned"], "Incorrect replan count")
            for slot, result in zip(table["slots"], pool.map(physical.evaluate, payloads), strict=True):
                for name in arms:
                    t = result[name]["first_change"]
                    check(t is None or t >= earliest[name], "Altered before intervention time")
                records[slot]["results"] = result
            evidence[key] = dict(raw=raw["inputs"][key]["direct"], physical=digest(table["physical"]))
            rows.extend(records)
            print("Replayed", key, len(payloads), flush=True)
    groups = {}
    for label in ("validation", "replication"):
        selected = [r for r in rows if r["panel"] == label]
        check(len(selected) == 1800 and {r["weight"] for r in selected} == set(TRAIN), "Incomplete weights")
        groups[label] = {ref: physical.compare(selected, arms, ref) for ref in bases}
        for report in groups[label].values():
            for name, item in report["methods"].items():
                item["direct_exposed"] = sum(r["steps"] >= earliest[name] for r in selected)
    return dict(scope="development_known_second_plan_replays", rows=rows, summary=groups, cells=evidence,
                first_possible=earliest)
