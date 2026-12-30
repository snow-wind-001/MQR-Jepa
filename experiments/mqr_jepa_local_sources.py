"""Reserve new PushT starts solely from the earlier normalizer's episode IDs."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.mqr_jepa_intact_audit import EVAL, check, dev_starts, digest, read, starts_from_rows
from experiments import mqr_jepa_clean_pusht as old
from experiments.mqr_jepa_intact_eval import sha256_file

SEED = 81557
DRAWS = tuple(56001+101*i for i in range(48))
GROUPS = {"episode":DRAWS[:12],"reserve":DRAWS[12:]}
PROTOCOL = ROOT/"analysis/mqr_jepa_local_sources_protocol.md"
PARENT = "26577cb6893277b5073cf0e6d26d0117b8c5af419c2106b4cc39fe64b9aa8fe5"


def allocate(pool: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    if (pool.ndim!=1 or lengths.ndim!=1 or (pool<0).any() or (pool>=len(lengths)).any()
            or len(pool)!=len(np.unique(pool))):
        raise ValueError("Repeated or invalid pool")
    eligible = np.sort(pool[lengths[pool]>25])
    draws = np.random.default_rng(SEED).choice(eligible,(len(DRAWS),100),replace=False)
    train = np.setdiff1d(pool,draws.ravel())
    check(len(train)>0 and len(train)+draws.size==len(pool),"No independent normalizer")
    return train,draws


def prepare() -> tuple[dict,dict,dict]:
    """Bind starts, action histories and a new common scale without viewing any rollout."""
    import h5py
    import hdf5plugin  # noqa: F401
    from sklearn.preprocessing import StandardScaler

    prior_paths,assignment,_ = old.prepare()
    check(old.panel.selection(old.OUT,PARENT)["design"]["assignments"]==assignment,"Different old allocation")
    base = read(prior_paths[old.DRAWS[0]])
    pool = np.array(base["splits"]["train"])
    check(len(pool)==9652 and all(read(p)["splits"]["train"]==pool.tolist() for p in prior_paths.values()),
          "Different source universe")
    with h5py.File(old.HOME/"datasets/pusht_expert_train.h5","r") as archive:
        ids = archive["episode_idx"][:].ravel().astype(np.int64)
        times = archive["step_idx"][:].ravel().astype(np.int64)
        lengths = archive["ep_len"][:].ravel().astype(np.int64)
        offsets = archive["ep_offset"][:].ravel().astype(np.int64)
        cmd = archive["action"][:]
    check(sha256(lengths.tobytes()).hexdigest()==base["episode_lengths_sha256"],"Length discrepancy")
    excluded = {e for s in EVAL for e,t in starts_from_rows(ids,times,s)}
    for p in prior_paths.values():
        excluded.update(read(p)["splits"]["test"])
    check(excluded.isdisjoint(pool),"Repeated public or previous origins")
    train,groups = allocate(pool,lengths)
    new = cmd[np.isin(ids,train)]
    scaler = StandardScaler().fit(new[np.isfinite(new).all(1)])
    normalizer = digest(np.stack([scaler.mean_,scaler.scale_]))
    resets = {d+i for d in DRAWS for i in range(100)}
    check(len(resets)==groups.size and min(resets)>max(old.DRAWS)+99 and len(train)==4852,"Reused resets")
    paths,facts = {},{}
    for d,group in zip(DRAWS,groups,strict=True):
        f = old.HOME/"cache"/f"local-split-pusht-{d}.json"
        val = np.setdiff1d(np.arange(len(lengths)),np.union1d(group,train))
        item = dict(base,seed=SEED,splits=dict(train=train.tolist(),test=sorted(group.tolist()),val=val.tolist()))
        if not f.exists():
            old.panel.create(f,item)
        check(item==read(f),"Changed manifest")
        paths[d] = f
        # The remaining groups are still unassigned. Do not fetch their specific start histories.
        if d in GROUPS["episode"]:
            starts = dev_starts(item["splits"]["test"],lengths,100,d)
            history = np.zeros((100,5,2),dtype=np.float32)
            for i,(e,t) in enumerate(starts):
                if t:
                    end,k = offsets[e]+t,min(t,5)
                    history[i,-k:] = np.nan_to_num(cmd[end-k:end])
            facts[str(d)] = dict(manifest_sha256=sha256_file(f),starts=starts,
                                 action_statistics_sha256=normalizer,initial_history_sha256=digest(history))
    metadata = dict(seed=SEED,protocol=sha256_file(PROTOCOL),parent=PARENT,
                    origins=len(pool),selected=int(groups.size),scaler=len(train),scale=normalizer,
                    groups={k:list(v) for k,v in GROUPS.items()},draws={str(d):sha256_file(p) for d,p in paths.items()})
    return paths,metadata,facts


if __name__=="__main__":
    _,spec,_ = prepare()
    print("Bound origins",spec["selected"],spec["scaler"],spec["scale"])
