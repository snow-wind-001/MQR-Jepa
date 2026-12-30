"""Independent column reconstruction and ordered, selected-feedback replay on synthetic streams."""
import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis import mqr_jepa_frame_growth as audit
from experiments import mqr_jepa_frame_growth as trial

frame,run = trial.memory,trial.run


class StreamTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(431)
        self.models = [trial.value.ReturnMemory("ring",2).double().eval() for _ in range(3)]
        self.weights = [run.fit.state(model) for model in self.models]

    def test_explicit_rotation_matrices(self):
        x = trial.value.Events(torch.randn(6,5,20,dtype=torch.double),
                               torch.randn(6,5,5,10,dtype=torch.double))
        for depth in (1,2,3):
            for style in frame.STYLES:
                observed = frame.features(self.models[0],x,depth,style)
                ref,orth = audit.columns(self.weights[0],x.base.numpy(),x.delta.numpy(),depth,style)
                np.testing.assert_allclose(run.array(observed),ref,atol=1.e-13,rtol=1.e-13)
                self.assertLess(orth,2.e-14)

    def test_ridge_does_not_need_prior_rows(self):
        initial = torch.empty(0,dtype=torch.double)
        head = frame.Ridge.empty(initial,3)
        sequence = []
        for n in (2,8,6,4):
            x = torch.randn(n,16,dtype=torch.double)
            y = torch.randn(n,3,dtype=torch.double)
            ref = audit.fit(sequence,x.numpy(),3)
            np.testing.assert_allclose(head.predict(x).numpy(),ref,atol=1.e-12)
            head.append(x,y)
            sequence.append((x.numpy(),y.numpy()))

    def test_last_column_can_reverse_the_second_columns_decision(self):
        # The second column alone rescues the example. A harmful third column
        # must be detectable even when masking all additions changes no choice.
        scores = torch.zeros(3,3,1,5,dtype=torch.double)
        scores[0,:,:,1],scores[1,:,:,2],scores[2,:,:,1] = .6,.7,.9
        correction = torch.zeros(1,5,3,dtype=torch.double)
        plans = frame.Plans(torch.zeros(1,5,3,16),correction,scores,scores,
                            trial.decision(scores[-1],False))
        views = trial.masked(scores[0],plans,3,False)
        y = np.array([False,False,True,False,False])
        self.assertFalse(y[plans.action.item()])
        self.assertTrue(y[views["previous"].item()])
        self.assertFalse(y[views["mask"].item()])
        self.assertEqual(trial.masked(scores[0],plans,1,False)["previous"].item(),1)

    def test_complete_stream_has_same_independent_labels_and_admission(self):
        n = 6
        keys = ["test-"+str(i) for i in range(14)]
        store,phase = {},[]
        for i,key in enumerate(keys):
            rows = torch.arange(n) < (0 if i in (0,6) else 5)
            feature = torch.randn(n,5,20,dtype=torch.double)
            changes = torch.zeros(n,1,5,10,dtype=torch.double)
            early = trial.value.Events(feature,changes)
            num = int(rows.sum())
            x = torch.randn(num,5,20,dtype=torch.double)
            delta = torch.randn(num,5,5,10,dtype=torch.double)
            base = torch.randn(num,192,dtype=torch.double)
            obs = torch.randn(num,192,dtype=torch.double)
            target = torch.randn(num,192,dtype=torch.double)
            p = torch.randn(num,5,192,dtype=torch.double)
            measurement = trial.value.evidence(base,obs,target,p)
            block = run.Block(feature,changes,x,delta,feature[rows],measurement,rows)
            new = {}
            for name,v in (("start",obs),("target",target),("paths",p)):
                new[name] = np.zeros((n,6,*v.shape[1:]))
                new[name][rows.numpy(),5] = v.numpy()
            y = torch.rand(num,5)<.5
            store[key] = early,block,(base,obs,target,p),new,y

        def start(data,key):
            phase.append((key,"issue"))
            return store[key][0],None

        def observe(data,key,old):
            self.assertEqual(phase[-1],(key,"issue"))
            for name in frame.KINDS:
                self.assertTrue((root/key/(name+"-first.npz")).exists())
            phase.append((key,"arrive"))
            return store[key][1:3]

        def reward(data,key,chosen,live):
            self.assertEqual(phase[-1],(key,"arrive"))
            for name in frame.KINDS:
                self.assertTrue((root/key/(name+"-second.npz")).exists())
            phase.append((key,"commit"))
            return {name:store[key][-1][torch.arange(live.sum()),index] for name,index in chosen.items()}

        args = argparse.Namespace(task="demo",pilot=1,verify=False)
        with tempfile.TemporaryDirectory() as tmp, patch.object(trial,"paths",return_value=keys), \
                patch.object(trial,"start",start),patch.object(trial,"observe",observe), \
                patch.object(trial,"reward",reward),patch("builtins.print"):
            root = Path(tmp)
            submitted = trial.play(root,args,self.models,None,0,False,device="cpu")
            self.assertEqual(len(phase),3*len(keys))
            agents = {k:audit.History(k) for k in frame.KINDS}
            for key in keys:
                early,block,observation,new,y = store[key]
                z,o,*_ = observation
                row = tuple(run.array(t) for t in block)
                prior = audit.probabilities(self.weights,row,row[5])
                for k in frame.KINDS:
                    action,event = agents[k].record(key,root,submitted[key][k],row,
                        self.weights,new,(o-z).numpy(),prior,y.numpy(),False)
                    self.assertEqual(len(action[k]),len(y))
                    self.assertLess(event["query_error"],1.e-10)
            args.verify = True
            again = trial.play(root,args,self.models,None,0,False,device="cpu")
            self.assertEqual(submitted,again)

    def test_empty_pilot_and_aggregate_write_verifiable_receipts(self):
        # Empty survivor sets are legal. Exercise both file writers, including the
        # aggregate, with temporary inputs and no access to research recordings.
        args = argparse.Namespace(task="example",pilot=1,verify=False)
        x = torch.zeros(16,5,20,dtype=torch.double)
        delta = torch.zeros(16,5,5,10,dtype=torch.double)
        live = torch.zeros(16,dtype=torch.bool)
        block = run.Block(x,delta,x[:0],delta[:0],x[:0],x.new_empty((0,7)),live)
        z = x.new_empty((0,192))
        obs = (z,z,z,x.new_empty((0,5,192)))
        key = "pilot-000"
        plan = np.zeros((16,10,5,192))
        old = dict(paths=plan)
        new = dict(paths=plan,start=plan[:,:,0],target=plan[:,:,0])
        sent = np.zeros((16,10,25,2))
        result = dict(success=np.ones((16,10),bool),active=np.zeros((16,10),bool),
                      sent=sent,effective=sent,stop=np.full((16,10),25))
        def answer(data,key,chosen,live):
            return {k:torch.empty(0,dtype=torch.bool) for k in chosen}

        with tempfile.TemporaryDirectory() as tmp, patch("builtins.print"), \
                patch.object(trial,"start",return_value=(trial.value.Events(x,delta[:,:1]),None)), \
                patch.object(trial,"observe",return_value=(block,obs)),patch.object(trial,"reward",answer):
            root = Path(tmp)
            cache = root/"cache"
            fitted = root/"fitted"
            entries = {}
            for seed,params in zip(run.SEEDS,self.weights,strict=True):
                weights = run.fit.retain(fitted/"ring"/str(seed)/"1.npz",params,False)
                entries[str(seed)] = dict(selected="1",candidates={"1":dict(weights=weights)})
            model = dict(fallback=False,models=dict(ring=entries))
            book = dict(methods=dict(ring=run.fit.retain(fitted/"ring.npz",dict(action=np.zeros(16)),False)))
            inputs = argparse.Namespace(cache=cache,cfg=dict(origins=[[i,0] for i in range(16)]),
                                        physical=dict(batches={key:dict(arrays={})}))
            trial.sim.save(root/"design.json",{},False)
            logs = trial.play(cache,args,self.models,inputs,audit.TRAIN[0],False,device="cpu")
            submission = dict(design=trial.sha(root/"design.json"),logs={str(audit.TRAIN[0]):logs})
            trial.sim.save(root/"submitted.json",submission,False)
            with patch.object(audit,"binding",return_value=(root,cache,submission)), \
                    patch.object(trial,"parents",return_value=(root,fitted,model,book,inputs)), \
                    patch.object(run,"material",return_value=(old,new,None)), \
                    patch.object(audit.ref,"descriptors",return_value=tuple(run.array(v) for v in block)), \
                    patch.object(run.plan,"get",return_value=result):
                for flag in (False,True):
                    args.verify = flag
                    audit.check_all(args)
                self.assertTrue((root/"audit.verified.json").is_file())
                pilot = audit.read(root/"audit.json")
                self.assertEqual(pilot["stats"]["live"],0)
                self.assertTrue(all(row["changed"]==0 for row in pilot["stats"]["controls"].values()))
                data = run.fit.retrieve(cache/"rows.npz",pilot["arrays"])
                full = audit.combine([data]*48)
                timeline = pilot["timeline"]*48
                stats = audit.summaries(full,timeline)
                self.assertEqual(stats["updates"]["grow"]["max_bytes"],28800)
                last = {k:dict(v) for k,v in timeline[-1].items()}
                last["grow"]["bytes_after"] *= 2
                self.assertEqual(audit.summaries(full,timeline[:-1]+[last])["updates"]["grow"]["max_bytes"],57600)
                expanded = root/"expanded"
                sign = run.fit.retain(expanded/"rows.npz",full,False)
                trial.sim.save(expanded/"submitted.json",submission,False)
                report = dict(pilot,stats=stats,timeline=timeline,arrays=sign)
                for flag in (False,True):
                    trial.sim.write(expanded/"audit.json",report,flag)
                with patch.object(audit,"binding",return_value=(expanded,expanded,submission)), \
                        patch.object(run.src,"OUT",root):
                    for flag in (False,True):
                        audit.aggregate(flag)
                self.assertTrue((root/"frame_growth.verified.json").is_file())
                self.assertEqual(audit.read(root/"frame_growth.json")["overall"]["n"],768*len(audit.TASKS))


if __name__=="__main__":
    unittest.main()
