"""Unknown changes in MuJoCo. Local readout vs ring trials on completed history."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from experiments import mqr_jepa_interaction_growth as g
from mqr.jepa.interaction_ring import MemoryBranch
from mqr.jepa.stream_admission import StreamAdmission

ROOT = Path(__file__).resolve().parents[1] / "analysis/skill_checkpoints/growth05"
BATCH, LENGTH = 8, 192
# Extra stress panel only. Cross three body responses with two previously
# unseen damping levels. None of these parameters is given to the learner.
NOVEL = {f"{body}_{motor}": dict(cube_mass=mass, floor_friction=friction,
                                pusher_damping=damping, pusher_gear=18.)
         for body, mass, friction in (("dense_slick", 1.55, .09), ("light_tacky", .24, .80),
                                      ("medium", .95, .32))
         for motor, damping in (("fast", 2.7), ("slow", 7.5))}


def schedule(seed: int, novel: bool = False) -> list[str]:
    """Evaluator only. Hidden change points need not align with learner packets."""
    rng = np.random.default_rng([20270116 if novel else 20270106, seed])
    names = []
    while len(names) < LENGTH:
        for setting in rng.permutation(tuple(NOVEL) if novel else g.SETTINGS):
            names.extend([str(setting)] * int(rng.integers(6, 16)))
    return names[:LENGTH]


def fixture(env, seed: int, name: str, index: int):
    if name not in NOVEL:
        return g.episode(env, seed, name, index, 2)
    seq = np.random.SeedSequence([20270105, seed, 3, index])
    geom, jitter = seq.generate_state(2, np.uint64)
    return g.p1._build_probe_dynamics_episode(
        env, regime_name="nominal", geom_seed=int(geom), phys_jitter_seed=int(jitter),
        shift_split="heldout_unseen", custom_phys_override=NOVEL[name])


def extract(row: dict, i: int) -> dict:
    """Only expose actual transitions. Drop metadata, simulator state and padding."""
    t = int(row["steps"][i])
    cols = dict(z=t+1, memory=t, action=t, nominal=t, tokens=t+9)
    item = {k: row[k][i, :n].clone() for k, n in cols.items()}
    item.update({k: row[k][i].clone() for k in ("goal", "success", "steps")})
    return item


def pack(items: list[dict], root: MemoryBranch) -> dict:
    pad = torch.nn.utils.rnn.pad_sequence
    row = {k: (pad([x[k] for x in items], batch_first=True)
               if items[0][k].ndim == 2 else torch.stack([x[k] for x in items])) for k in items[0]}
    row["memory"] = row["memory"] + root(row["tokens"])
    return row


@torch.no_grad()
def query(model, eps: list, signs: np.ndarray, root: MemoryBranch) -> np.ndarray:
    """Build keys only from real probe commands and the corresponding observations."""
    obs = np.stack([e.obs_seq[:11] for e in eps])
    act = np.stack([e.hist_actions[:10] for e in eps])
    act[:, :, 1] *= signs[:, None]
    delta = g.c.a.innovations(model, obs, act)
    tokens = np.concatenate((delta, act, obs[:, 1:, [2, 3, 6, 7]]), axis=-1)
    return root.cell(torch.from_numpy(tokens)).numpy()


class RoutedDelta:
    """One residual correction per row, zero elsewhere. Preserve original batch shape."""
    def __init__(self, heads: tuple):
        self.parts = [(b, torch.tensor([i for i, x in enumerate(heads) if x is b]))
                      for b in dict.fromkeys(heads) if b is not None]

    def initial(self, batch: int) -> torch.Tensor:
        h = torch.zeros(batch, 16)
        for b, ids in self.parts:
            h[ids] = b.initial(len(ids))
        return h

    def write(self, x: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        h = torch.zeros_like(state)
        for b, ids in self.parts:
            h[ids] = b.write(x[ids], state[ids])
        return h

    def read(self, state: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(state)
        for b, ids in self.parts:
            out[ids] = b.read(state[ids])
        return out


class Trials:
    """Fit in isolation. The two alternatives see the same outcomes and optimizer steps."""
    def __init__(self, model, root: MemoryBranch, seed: int):
        self.model, self.root, self.seed = model, root, seed
        self.train_model = copy.deepcopy(model).to("cuda:0")
        self.pending, self.selected, self.limited = {}, {}, {}

    def train(self, i: int, records: list) -> None:
        data = g.tensor_data(pack(records, self.root), "cuda:0")
        self.pending[i] = {}
        for name in ("readout", "grow"):
            fresh = copy.deepcopy(self.root)
            with torch.no_grad():
                fresh.projection.weight.zero_()
            branch = g.fit(self.train_model, data, fresh, 10, self.seed*100+i, readout=name=="readout")
            if name == "readout":
                if not torch.equal(branch.cell.weight, self.root.cell.weight):
                    raise RuntimeError("Frozen rotation changed")
                branch.cell = self.root.cell
            self.pending[i][name] = branch

    def validate(self, i: int, records: list) -> dict:
        data = pack(records, self.root)
        return {name: g.metrics(self.model, data, candidate)
                for name, candidate in {"keep": None, **self.pending[i]}.items()}

    def publish(self, events: list) -> None:
        for entry in events:
            if entry["event"] == "trial":
                continue
            i = entry["region"]
            choices = self.pending.pop(i)
            for table, field in ((self.selected, "event"), (self.limited, "limited")):
                if entry[field] != "keep":
                    table[i] = choices[entry[field]]


def score_returns(names: list[str], past: set, routes: np.ndarray, revisits: np.ndarray,
                  live: tuple, root: MemoryBranch, runs: dict) -> dict:
    """Evaluator-only identity check after all policies have finished a batch.

    A return must follow actual use on that same hidden condition in an
    earlier batch. The shared masked arm removes only returning corrections,
    so slicing its independent rows yields a paired intervention on old rings.
    """
    keys = [(int(i), name) for i, name in zip(routes, names, strict=True)]
    used = np.array([b is not None for b in live])
    grown = np.array([b is not None and b.cell is not root.cell for b in live])
    eligible = used & revisits & np.array([k in past for k in keys])
    past.update(k for k, present in zip(keys, used, strict=True) if present)
    result = {}
    for name, mask in (("ring", eligible & grown), ("readout", eligible & ~grown)):
        result[name] = g.paired(runs["mask_return"], runs["online"], mask)
        result[name]["masked_collisions"] = int(runs["mask_return"]["wall"][mask].sum())
    return result


def run(seed: int, cache: Path, *, novel: bool = False) -> dict:
    model, source, env, banks = g.prepare(seed, cache)
    parent = json.loads((ROOT / f"{seed}.json").read_text())
    if seed != parent["seed"] or source != parent["source"]:
        raise ValueError("Wrong initial checkpoint")
    root = MemoryBranch("ring", seed)
    root.load_state_dict({k: torch.as_tensor(v) for k, v in parent["learned_ring"].items()})
    root.requires_grad_(False).eval()
    gate, trials = StreamAdmission(), Trials(model, root, seed)
    events, packets, starts, used_pairs = [], [], set(), set()
    names = schedule(seed, novel)
    for off in range(0, LENGTH, BATCH):
        eps = [fixture(env, seed, names[i], i) for i in range(off, off+BATCH)]
        starts.update(g.f.start_id(ep) for ep in eps)
        plan = g.c.propose(model, eps, banks)[0]["jepa"]
        keys = query(model, eps, plan[1], root)
        routes, revisits = gate.begin(keys)
        live = tuple(trials.selected.get(i) for i in routes)
        limited = tuple(trials.limited.get(i) for i in routes)
        masked = tuple(None if r else h for h, r in zip(live, revisits, strict=True))
        options = {"frozen05": (None,)*BATCH, "online": live, "readout_only": limited, "mask_return": masked}
        # No algorithm sees another arm's observations or rewards. An undecided
        # region executes the frozen branch in every arm, so its training
        # samples coincide. The two menus stop learning there after admission.
        runs, executed = {}, {}
        for method, heads in options.items():
            if heads not in executed:
                ext = (RoutedDelta(heads),) if any(heads) else ()
                executed[heads] = g.rollout(model, eps, plan, (root, *ext))
            runs[method] = executed[heads]
        if not torch.equal(root.cell(runs["online"]["tokens"][:, :10]), torch.from_numpy(keys)):
            raise RuntimeError("Probe differs from the controller's actual writes")
        packet = dict(batch=gate.batch, applied=sum(h is not None for h in live),
                      revisited=sum(h is not None and r for h, r in zip(live, revisits, strict=True)),
                      grew=sum(h is not None and h.cell is not root.cell for h in live),
                      arms={k: g.paired(runs["frozen05"], v) for k, v in runs.items()},
                      vs={k: g.paired(v, runs["online"]) for k, v in runs.items() if k != "online"})
        packet["revisited"] = int(packet["revisited"])
        packet["strict"] = score_returns(names[off:off+BATCH], used_pairs, routes, revisits,
                                         live, root, runs)
        packets.append(packet)
        decisions = gate.finish([extract(runs["online"], i) for i in range(BATCH)],
                                trials.train, trials.validate)
        trials.publish(decisions)
        events.extend(decisions)
        if decisions:
            print(seed, off, [(e["region"], e["event"]) for e in decisions], flush=True)
    if len(starts) != LENGTH:
        raise ValueError("Repeated deployment start")
    # Scoring code alone uses the generator's change points.
    cuts = [i for i in range(1, LENGTH) if names[i-1] != names[i]]
    weights = {int(i): {k: v.tolist() for k, v in b.state_dict().items()
                        if k.startswith("projection.") or b.cell is not root.cell}
               for i, b in trials.selected.items()}
    return dict(seed=seed, source=source, n=LENGTH, packet=BATCH, counts=dict(Counter(names)),
                changes=len(cuts), inside_packet=sum(bool(i % BATCH) for i in cuts),
                stream_digest=sha256(" ".join(names).encode()).hexdigest(),
                events=events, packets=packets, regions=[
                    dict(center=r.center.tolist(), status=r.status, seen=r.seen) for r in gate.regions],
                increments={str(i): w for i, w in weights.items()})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=g.p1.DEV_SEEDS, required=True)
    p.add_argument("--cache", type=Path, default=Path(".external/jepa-study/cache/p1"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--novel", action="store_true", help="Separate unseen body/damping panel")
    args = p.parse_args()
    g.configure()
    g.f.emit(run(args.seed, args.cache, novel=args.novel), args.out, args.verify)


if __name__ == "__main__":
    main()
