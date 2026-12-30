"""Synthetic input audit of SWM and the E5 paper runtime. No expert episode is read."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import mqr_jepa_e5_runtime as e5


def commands(t: int) -> np.ndarray:
    return np.array([t/128., -t/256.],dtype=np.float32)


class SyntheticRows:
    """A synthetic, distinguishable action at every time for a single virtual source."""
    column_names = ("pixels","action")

    def get_col_data(self, name: str) -> np.ndarray:
        e5.require(name=="action","Only the width is needed")
        return np.empty((0,2),np.float32)

    def load_chunk(self, episodes, starts, ends) -> list:
        e5.require(list(episodes)==[0],"Unexpected source")
        start,end = starts[0],ends[0]
        return [dict(pixels=torch.zeros((end-start,3,224,224),dtype=torch.uint8),
                     action=np.stack([commands(j) for j in range(start,end)]))]


def probe(rt, causal: bool) -> list:
    """Use real SWM preprocessing, action queue, E5 coercion and simulation with mock proposals."""
    from experiments.mqr_jepa_intact_world import close_world
    from experiments.mqr_jepa_intact_reset import fixed_start
    from sklearn.preprocessing import StandardScaler

    records = []

    class Actuator:
        actor_warmstart = True

        def get_action(self, info, horizon):
            x = info["action"]
            e5.require(horizon==5 and x.shape[:2]==(1,1),"Unknown SWM queue layout")
            block = rt.jepa.JEPA._coerce_action_history(self,x,batch_size=1,seq_len=1,
                                                        action_dim=10,device="cpu",dtype=torch.float32)
            records.append(block[0,0].reshape(5,2).numpy().tolist())
            return torch.tensor(np.stack([commands(j) for j in range(41,66)])).reshape(1,5,10)

    swm = rt.eval.swm
    dataset = SyntheticRows()
    scaler = StandardScaler().fit(np.array([[-1.,-1.],[1.,1.]]))
    plan = swm.PlanConfig(horizon=5,receding_horizon=5,action_block=5)
    solver = rt.prior_only_solver.PriorOnlySolver(Actuator(),device="cpu")
    policy = swm.policy.WorldModelPolicy(solver=solver,config=plan,
        process={"action":rt.history.BlockStandardScaler(scaler) if causal else scaler})
    if causal:
        past = rt.history.build_initial_history(dataset,[0],[12],5)
        policy = rt.history.StatefulActionHistoryPolicy(policy,past)
    world = swm.World(env_name="swm/PushT-v1",num_envs=1,max_episode_steps=100,image_shape=(224,224))
    try:
        world.set_policy(policy)
        with fixed_start(swm.World,512):
            world.evaluate(dataset=dataset,episodes_idx=[0],start_steps=[12],goal_offset=25,eval_budget=26)
    finally:
        close_world(world)
    e5.require(len(records)==2,"Both solves are required")
    return records


def windows(rt) -> list:
    """Route distinct tags through the release's own rollout_one_step, without a trained model."""
    records = []
    class Tags:
        def action_encoder(self, x):
            records.append(x[0,:,0].tolist())
            return x

        def predict(self, z, y):
            return z+0.*y

    x = torch.zeros((1,1,1))
    history = torch.full_like(x,-1.)
    for i in range(1,6):
        x, history = rt.jepa.JEPA.rollout_one_step(Tags(),x,torch.full((1,1),float(i)),history,3)
    return records


def audit() -> dict:
    rt = e5.start()
    bare, adapter = probe(rt,False), probe(rt,True)
    tags = windows(rt)
    assert_tags = [[1],[-1,2],[-1,1,3],[1,2,4],[2,3,5]]
    e5.require(tags==assert_tags, "Unexpected E5 internal history")
    expected = [[commands(i) for i in indices] for indices in (range(7,12),range(61,66))]
    e5.require(np.array_equal(adapter,expected), "Causal command boundary violated")
    return dict(release=e5.fingerprint(), file=e5.sha(Path(__file__)), start=12,
                nominal_steps=[41,65], synthetic=True, raw=bare, causal=adapter, predictor=tags)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    data = audit()
    from experiments.mqr_jepa_predictor_clips import OUT,save
    path = OUT.parents[1]/"e5_history"/"synthetic.json"
    save(path,data,args.verify)
    for k in ("raw","causal"):
        print(k,np.asarray(data[k])[:,:,0]*128.)
    print("predictor",data["predictor"])
