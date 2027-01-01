"""Recompute admission events, matched return effects and stream-level tests."""
from __future__ import annotations

from collections import Counter
import json

from analysis.mqr_jepa_skill_audit import ROOT, SEEDS, flip, require


def decision(scores: dict, growing: bool) -> str:
    """Independent arithmetic, without calling the deployed gate."""
    loss = {k: v["mse1"] + v["mse3"]/2 + v["mse5"]/4 + .10*v["brier"] + .20*v["actor"]
            for k, v in scores.items()}
    require(all(abs(scores[k]["objective"]-v) < 2.e-6 for k, v in loss.items()), "Objective mismatch")
    brier = scores["keep"]["brier"] + .01
    choice = "keep"
    if scores["readout"]["brier"] <= brier and loss["readout"] < .995*loss["keep"]:
        choice = "readout"
    if growing and scores["grow"]["brier"] <= brier and loss["grow"] < .99*loss[choice]:
        choice = "grow"
    return choice


def check(row: dict, seed: int) -> None:
    source = json.loads((ROOT / "growth05" / f"{seed}.json").read_text())
    require((row["seed"], row["source"]) == (seed, source["source"])
            and row["packet"] == 8 and row["n"] == sum(row["counts"].values()) == 192,
            "Incorrect seed or episode count")
    require(len(row["regions"]) <= 12 and sum(r["seen"] for r in row["regions"]) == 192,
            "Incomplete assignment")
    status, trials = {}, {}
    for e in row["events"]:
        i = e["region"]
        require(i not in status and 0 <= e["batch"] < 24, "Post-decision re-training")
        if e["event"] == "trial":
            require(i not in trials, "Repeated trial")
            trials[i] = e["batch"]
        else:
            require(i in trials and trials[i] < e["batch"], "Same-batch fit and validation")
            require(e["event"] == decision(e["scores"], True)
                    and e["limited"] == decision(e["scores"], False), "Wrong admission")
            status[i] = e["event"]
    for i, r in enumerate(row["regions"]):
        require(r["status"] == status.get(i, "trial" if i in trials else "collect"), "Bad region")
        params = row["increments"].get(str(i), {})
        require(("projection.weight" in params) == (r["status"] in ("grow", "readout"))
                and ("cell.weight" in params) == (r["status"] == "grow"), "Wrong capacity")
    require(len(row["packets"]) == 24, "Missing batch")
    for b, p in enumerate(row["packets"]):
        require(p["batch"] == b and 0 <= p["grew"] <= p["applied"] <= 8
                and sum(x["n"] for x in p["strict"].values()) <= p["revisited"] <= p["applied"],
                "Bad activation counters")
        for name, arm in p["arms"].items():
            base, online = p["arms"]["frozen05"], p["arms"]["online"]
            require(arm["success"] - base["success"] == arm["saved"] - arm["lost"]
                    and arm["saved"] + arm["lost"] <= arm["changed"] <= 8
                    and arm["success"] + arm["collisions"] <= arm["n"] == 8, "Invalid paired outcome")
            if name != "online":
                v = p["vs"][name]
                require(v["digest"] == online["digest"] and
                        v["saved"]-v["lost"] == online["success"] - arm["success"], "Invalid control")
        require(p["vs"]["mask_return"]["changed"] <= p["revisited"]
                and p["vs"]["readout_only"]["changed"] <= p["grew"], "Control changed elsewhere")


def report(folder: str) -> None:
    print(folder)
    data = [json.loads((ROOT / folder / f"{s}.json").read_text()) for s in SEEDS]
    for row, s in zip(data, SEEDS, strict=True):
        check(row, s)
    print("events", Counter(e["event"] for d in data for e in d["events"]))
    print("changes", sum(d["changes"] for d in data), "within", sum(d["inside_packet"] for d in data))
    packets = [p for d in data for p in d["packets"]]
    print("access", {k: sum(p[k] for p in packets) for k in ("applied", "grew", "revisited")})
    for name in packets[0]["arms"]:
        print(name, {k: sum(p["arms"][name][k] for p in packets)
                     for k in ("success", "collisions", "changed", "saved", "lost")})
    for name in packets[0]["vs"]:
        diffs = [sum(p["vs"][name]["saved"] - p["vs"][name]["lost"] for p in d["packets"]) for d in data]
        print("online minus", name, diffs, "p_two", flip(diffs))
    for kind in ("ring", "readout"):
        print("previous use on same physics", kind,
              {k: sum(p["strict"][kind][k] for p in packets)
               for k in ("n", "success", "collisions", "masked_collisions", "saved", "lost", "changed")})


if __name__ == "__main__":
    for directory in ("stream06", "novel06"):
        report(directory)
