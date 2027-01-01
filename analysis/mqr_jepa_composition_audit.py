"""Check frozen-bank identity and paired scores for both compositional panels."""
from __future__ import annotations

import json

from analysis.mqr_jepa_reuse_audit import COMBOS
from analysis.mqr_jepa_skill_audit import ROOT, SEEDS, SHIFTS, flip, report, require

ARMS = ("base", "prior", "sign_only", "skill_only", "unbounded", "jepa", "matched",
        "velocity", "static_guard")


def compare(row: dict, actual: dict, ref: dict) -> None:
    s, b = row["success"], ref["success"]
    require(all(row[k] == actual[k] for k in ("success", "collisions", "steps", "digest"))
            and 0 <= s <= s+row["collisions"] <= 24 and 24 <= row["steps"] <= 1200
            and s-b == row["saved"]-row["lost"]
            and 0 <= row["saved"] <= 24-b and 0 <= row["lost"] <= b
            and row["saved"]+row["lost"] <= row["changed"] <= 24,
            "Inconsistent paired scores")
    if not row["changed"]:
        require(row["digest"] == ref["digest"], "Identical commands with different outcome")


def read(seed: int, panel: str) -> dict:
    original = json.loads((ROOT / "reuse" / f"{seed}.json").read_text())
    row = json.loads((ROOT / panel / f"{seed}.json").read_text())
    require(row["seed"] == seed and row["source"] == original["source"]
            and row["test_per_setting"] == 24 and row["offset"] == {"compose": 100, "check": 200}[panel]
            and original["start_digest"] != row["start_digest"]
            and set(row["settings"]) == {"nominal", *SHIFTS, *COMBOS}, "Unexpected panel")
    for method in ("selected", "static_guard"):
        keys = row["lookup"][method]
        heads = keys["jepa"]["heads"]
        require(keys["reference"] in (-1, 1) and heads == keys["velocity"]["heads"]
                and all(h in original["policies"][method]["heads"] for h in heads),
                "Changed a trained head")
    for item in row["settings"].values():
        routes, methods = item["routes"], item["methods"]
        require(set(methods) == set(ARMS) and set(item["vs"]) == set(ARMS)-{"jepa"},
                "Missing control")
        require(sum(routes[k] for k in ("positive", "negative", "ambiguous")) == 24
                and sum(routes["jepa"]) == routes["reversed"] == sum(routes["velocity"])
                and 0 <= routes["reversed"] <= 24, "Invalid routing totals")
        for m in methods.values():
            compare(m, m, methods["base"])
        for ref, pair in item["vs"].items():
            compare(pair, methods["jepa"], methods[ref])
        compare(item["matched_vs_prior"], methods["matched"], methods["prior"])
        require(item["matched_vs_prior"]["changed"] <= sum(routes["jepa"][1:]),
                "Unmatched head changed physical actions")
    return row


def main() -> None:
    first = [read(s, "compose") for s in SEEDS]
    second = [read(s, "check") for s in SEEDS]
    for a, b in zip(first, second, strict=True):
        require(a["lookup"] == b["lookup"] and a["start_digest"] != b["start_digest"],
                "Different lookup banks or duplicate panel")
    for label, data in (("compose", first), ("check", second)):
        for group in (("nominal",), SHIFTS, COMBOS):
            print(label, group)
            report(data, ARMS if group == COMBOS else ("prior", "jepa", "matched"), group)
            rows = [d["settings"][k] for d in data for k in group]
            print("reused heads", sum(sum(r["routes"]["jepa"][1:]) for r in rows))
            for name, pairs in (("matched vs prior", [r["matched_vs_prior"] for r in rows]),
                                ("jepa vs prior", [r["vs"]["prior"] for r in rows]),
                                ("jepa vs velocity", [r["vs"]["velocity"] for r in rows])):
                print(name, {f: sum(x[f] for x in pairs) for f in ("saved", "lost", "changed")})
        for ref in ("prior", "sign_only", "skill_only", "unbounded", "velocity", "static_guard"):
            diff = [sum(d["settings"][k]["methods"]["jepa"]["success"]
                        - d["settings"][k]["methods"][ref]["success"] for k in COMBOS) for d in data]
            print("jepa minus", ref, diff, "p_two", flip(diff))


if __name__ == "__main__":
    main()
