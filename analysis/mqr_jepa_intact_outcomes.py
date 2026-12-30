"""E1 paired success accounting and sensitivity to repeated source episodes.

The registered endpoint includes the entire panel. Equal-episode weighting
and the cluster resampling below describe sensitivity conditional on the
released policies, not uncertainty from training new models.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.mqr_jepa_intact_audit import audit, check, read

RESAMPLES = 10000
SEED = 32761


@dataclass(frozen=True)
class Outcomes:
    """Paired rows. Keys hold task, training seed, source episode and offset."""

    task: np.ndarray
    train: np.ndarray
    start: np.ndarray
    live: np.ndarray
    success: dict[str, np.ndarray]

    def validate(self) -> None:
        n = len(self.task)
        check(n > 0 and self.start.shape == (n, 2) and self.train.shape == self.task.shape == (n,)
              and self.live.shape == (n,) and self.live.dtype == bool, "Invalid paired design")
        check("direct" in self.success and len(self.success) > 1, "Missing reference or intervention")
        for y in self.success.values():
            check(y.shape == (n,) and np.isin(y, [0, 1]).all() and (y[~self.live] == 1).all(),
                  "Missing outcomes or inconsistent early success")
        counts = np.array([[np.sum((self.task == t) & (self.train == s)) for s in np.unique(self.train)]
                           for t in np.unique(self.task)])
        check((counts == counts[0, 0]).all(), "Unbalanced task or training weights")


def load_rows(folder: Path, modes: list[str]) -> Outcomes:
    """The main audit validates actions, renderers, starts and full episode denominators."""
    tasks, seeds, starts, live = [], [], [], []
    success = {m: [] for m in modes}
    for path in sorted(folder.glob("*-s*-e*-direct.json")):
        direct = read(path)
        n = direct["n_eval"]
        tasks.extend([direct["task"]] * n)
        seeds.extend([direct["train_seed"]] * n)
        starts.extend(direct["starts"])
        replan = np.array(direct["trace"]["live_steps"]) > 25
        live.extend(replan)
        for name, values in success.items():
            row = read(path.with_name(path.name.removesuffix("-direct.json")+f"-{name}.json"))
            check(row["mode"] == name and row["starts"] == direct["starts"] and
                  np.array_equal(np.array(row["trace"]["live_steps"]) > 25, replan),
                  "Different episode or intervention boundary")
            values.extend(row["episode_successes"])
    data = Outcomes(np.asarray(tasks), np.asarray(seeds), np.asarray(starts), np.asarray(live),
                    {m: np.asarray(values, dtype=np.int64) for m, values in success.items()})
    data.validate()
    return data


def counts(proposed: np.ndarray, other: np.ndarray, live: np.ndarray) -> dict:
    """The conditional contrast uses all eligible slots, including zero interventions."""
    n = len(proposed)
    change = proposed.astype(int) - other.astype(int)
    check(not change[~live].any() and n > 0, "Unpaired first horizon")
    return {"n": n, "early": int((~live).sum()), "replanned": int(live.sum()),
            "candidate": int(proposed.sum()), "reference": int(other.sum()),
            "rescued": int((change > 0).sum()), "harmed": int((change < 0).sum()),
            "delta": float(change.mean()), "delta_replanned": float(change[live].mean()) if live.any() else None}


def conditional_clusters(starts: np.ndarray, difference: np.ndarray, rng: np.random.Generator,
                         repeats: int) -> tuple[dict, np.ndarray]:
    """Resample source episodes with all starts, draws, arms and weights kept together.

    difference has shape [rows, contrasts]. Bootstraps preserve multiplicity
    within each cluster and use the sample's actual row denominator.
    """
    check(starts.ndim == difference.ndim == 2 and starts.shape == (len(difference), 2)
          and len(starts) and repeats > 0 and np.isin(difference, [-1, 0, 1]).all(),
          "Expected nonempty paired contrasts")
    def grouped(keys):
        ids, rev = np.unique(keys, axis=0, return_inverse=True)
        size = np.bincount(rev.ravel())
        total = np.zeros((len(ids), difference.shape[1]), dtype=np.int64)
        np.add.at(total, rev.ravel(), difference)
        return size, total
    sizes, delta = grouped(starts[:, :1])
    n = len(sizes)
    start_n, start_sum = grouped(starts)
    estimates = np.empty((repeats, difference.shape[1]), dtype=np.float64)
    for i in range(0, repeats, 128):
        idx = rng.integers(n, size=(min(128, repeats-i), n))
        estimates[i:i+len(idx)] = delta[idx].sum(1) / sizes[idx].sum(1)[:, None]
    summary = {
        "unique_episodes": n, "unique_starts": len(start_n), "largest_episode_rows": int(sizes.max()),
        "equal_episode_delta": (delta / sizes[:, None]).mean(0).tolist(),
        "equal_start_delta": (start_sum / start_n[:, None]).mean(0).tolist(),
        "net_positive_episodes": (delta > 0).sum(0).tolist(),
        "net_negative_episodes": (delta < 0).sum(0).tolist(),
        "conditional_percentiles": np.quantile(estimates, [.025, .975], axis=0).T.tolist(),
    }
    return summary, estimates


def analyze(data: Outcomes, candidate: str, controls: list[str], repeats: int = RESAMPLES) -> dict:
    data.validate()
    others = ["direct", *controls]
    check(candidate not in others and len(others) == len(set(others)) and
          set(data.success) == {candidate, *others}, "Inconsistent arms")
    tasks = np.unique(data.task)
    seeds = np.unique(data.train)
    proposed = data.success[candidate]
    contrasts = np.column_stack([proposed.astype(int)-data.success[m].astype(int) for m in others])
    result = {}
    distributions = []
    grouped = {}
    rng = np.random.default_rng(SEED)
    for task in tasks:
        at = data.task == task
        summary, estimates = conditional_clusters(data.start[at], contrasts[at], rng, repeats)
        grouped[str(task)] = summary
        distributions.append(estimates)
    percentiles = np.quantile(np.mean(distributions, axis=0), [.025, .975], axis=0).T
    for j, name in enumerate(others):
        y = data.success[name]
        by_seed = {}
        for seed in seeds:
            mask = data.train == seed
            by_seed[str(seed)] = counts(proposed[mask], y[mask], data.live[mask])
        d = np.array([r["delta"] for r in by_seed.values()])
        overall = counts(proposed, y, data.live)
        check(np.isclose(overall["delta"], d.mean()), "Different macro weights")
        tasks_report = {}
        for task in tasks:
            at = data.task == task
            tasks_report[str(task)] = {
                **counts(proposed[at], y[at], data.live[at]),
                "train_net_counts": {str(s): int(contrasts[at & (data.train == s), j].sum()) for s in seeds},
                **{k: v[j] if isinstance(v, list) else v for k,v in grouped[str(task)].items()},
            }
        pair = {"overall": overall, "by_task": tasks_report, "by_training_weight": by_seed,
                "conditional_percentiles": percentiles[j].tolist()}
        if len(seeds) == 3:
            signs = np.asarray(list(product((-1, 1), repeat=3)))
            pair["training_sign_flip_p_two"] = float(
                np.mean(np.abs(signs @ d) >= abs(d.sum()) - 1e-12))
        result[name] = pair
    # This is overlap of observed outcomes, not a deployed per-episode oracle.
    gains = (contrasts[:, 0] > 0)
    costs = (contrasts[:, 0] < 0)
    overlap = {}
    for name in controls:
        y = data.success[name]
        overlap[name] = {
            "also_rescued": int((gains & (y == 1)).sum()),
            "also_harmed": int((costs & (y == 0)).sum()),
            "candidate_rescues_not_shared": int((gains & (y == 0)).sum()),
            "candidate_harms_not_shared": int((costs & (y == 1)).sum()),
        }
    return {"candidate": candidate, "comparisons": result, "overlap_vs_direct": overlap,
            "resampling": {"seed": SEED, "repeats": repeats, "cluster": "task, source episode",
                           "conditional_on": "released training weights and sampled starts in each trajectory"}}


def report(folder: Path, developer_choice: str | None) -> dict:
    summary = read(folder/"summary.json")
    check(audit(folder) == summary, "Re-audit the panel before computing effects")
    registration = None
    if summary["split"] == "official":
        check(summary["full_released_design"] and developer_choice is None, "Use the locked primary contrast")
        lock = folder/"design.json"
        spec = read(lock)["design"]
        registration = sha256(lock.read_bytes()).hexdigest()
        candidate, controls = spec["candidate"], spec["controls"]
        check(set(summary["comparisons"]) == {"identity", candidate, *controls}, "Unregistered controls")
    else:
        check(developer_choice in summary["comparisons"] and developer_choice != "identity",
              "Specify a development candidate")
        from analysis.mqr_jepa_intact_effects import MATCHED
        candidate = developer_choice
        controls = [mode for mode in MATCHED.get(candidate, ()) if mode in summary["comparisons"]]
    data = load_rows(folder, ["direct", candidate, *controls])
    study = analyze(data, candidate, controls)
    main = study["comparisons"]["direct"]
    before = summary["comparisons"][candidate]
    check(all(main["overall"][new] == before["counts"][old] for new, old in (
        ("n", "denominator"), ("rescued", "rescued"), ("harmed", "harmed"),
        ("reference", "direct"), ("candidate", "adapted"), ("replanned", "replanned"))),
        "Primary effects changed")
    check(np.isclose(main["overall"]["delta"], before["delta"])
          and main.get("training_sign_flip_p_two") == before.get("sign_flip_p_two")
          and all(np.isclose(row["equal_episode_delta"], before["task_episode_weighted_delta"][task])
                  for task, row in main["by_task"].items()), "Seed or trajectory grouping changed")
    return {**study, "split": summary["split"], "selection": registration,
            "summary_sha256": sha256((folder/"summary.json").read_bytes()).hexdigest(),
            "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--dev-candidate")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = report(args.folder, args.dev_candidate)
    path = args.folder / f"outcomes_{result['candidate']}.json"
    if args.verify or path.exists():
        check(read(path) == result, "Different cluster analysis")
    else:
        path.write_text(json.dumps(result, allow_nan=False, sort_keys=True, indent=2) + "\n")
    for name, row in result["comparisons"].items():
        print(result["candidate"], "minus", name, row["overall"], row["conditional_percentiles"])


if __name__ == "__main__":
    main()
