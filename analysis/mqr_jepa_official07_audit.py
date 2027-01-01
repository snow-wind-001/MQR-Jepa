"""Dataset-free consistency checks for the two archived Reacher protocols."""
from collections import Counter
from hashlib import sha256
import json
from math import comb

from analysis.mqr_jepa_skill_audit import ROOT, flip, require


def load(study: str, stem: str) -> dict:
    return json.loads((ROOT / study / f"{stem}.json").read_text())


def intact() -> None:
    run = load("intact07", "continual")
    prior = load("intact07", "reacher")
    require(run["budget"] == 50 and len(run["cells"]) == 9, "Wrong panel")
    updates, events = Counter(), Counter()
    for r, old in zip(run["cells"], prior["cells"], strict=True):
        w = r["weight"]
        require(r["prior_samples"] == updates[w] and r["starts"] == old["starts"],
                "Unpaired starts or wrong feedback count")
        updates[w] += r["survivors"]
        events.update(e["event"] for e in r["admission"]["events"])
        for name, old_arm in old["methods"].items():
            require(r["methods"][name]["digest"] == old_arm["digest"], "Prior execution changed")
        for name, used in r["admission"]["used"].items():
            require(sum(used.values()) == r["survivors"], "Missing routing decision")
            if used["keep"] == r["survivors"]:
                require(r["methods"][name]["digest"] == r["methods"]["frozen"]["digest"],
                        "Inactive branch changed a rollout")
    for name, arm in run["totals"].items():
        by_weight = [sum(c["methods"][name]["success"] for c in run["cells"] if c["weight"] == w)
                     for w in updates]
        require(arm["by_weight"] == by_weight and sum(by_weight) == arm["success"],
                "Incorrect weight totals")
        for ref, row in arm["paired"].items():
            require(arm["success"] - run["totals"][ref]["success"] == row["saved"]-row["lost"],
                    "Mismatched paired gain")
        print("INTACT", name, by_weight, sum(by_weight))
    totals = run["totals"]
    print("admission", dict(events), "ring vs Direct p_two",
          flip([x-y for x, y in zip(totals["ring"]["by_weight"], totals["direct"]["by_weight"], strict=True)]))


def lewm() -> None:
    run = load("lewm07", "continual")
    legacy = json.dumps(load("lewm07", "result"), sort_keys=True).encode()
    require(sha256(legacy).hexdigest() == run["legacy_digest"], "Changed five-arm summary")
    require(run["order"] == ["dev", *map(str, range(10)), "public"], "Changed prior order")
    prior, counts, feedback, videos = 0, Counter(), Counter(), set()
    manifest = load("lewm07", "manifest")
    for name in run["order"]:
        row = run["batches"][name]
        ids = {p//201 for p in manifest["panels"][name]["rows"]}
        require(not videos.intersection(ids) and len(ids) == row["rows"] == 50, "Repeated source")
        videos.update(ids)
        require(row["preceding_examples"] == prior and row["rounds"] == 30*(50+row["active"]),
                "Invalid causal count or search budget")
        local = row["local_feedback"]
        require(local["submitted"] == local["routed"] + local["capacity_rejected"]
                and local["submitted"] == (0 if name == "public" else row["usable"]), "Feedback mismatch")
        prior += local["submitted"]
        feedback.update(local)
        for arm in ("dynamic", "readout_only"):
            if not row["usage"][arm]["applied"]:
                require(row["queues"][arm] == row["queues"]["ring"], "Inactive local control changed")
        for k, m in row["counts"].items():
            saved, lost = m["ring_saved"], m["ring_lost"]
            n = saved + lost
            prob = min(1., 2*sum(comb(n, i) for i in range(min(saved, lost)+1))/2**n)
            require(m["success"]+saved-lost == row["counts"]["ring"]["success"]
                    and m["p_two"] == prob, "Paired LeWM mismatch")
            if name != "public":
                counts[k] += m["success"]
            else:
                print("LeWM", k, "prior", counts[k], "public", m["success"], "p_two", prob)
    require(counts == run["support_success"], "Incorrect earlier totals")
    print("prior feedback", prior, "capacity rejections", feedback["capacity_rejected"])


if __name__ == "__main__":
    intact()
    lewm()
