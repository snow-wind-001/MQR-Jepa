"""A successful per-cell audit alone cannot release an aggregate with missing Cube receipts."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from analysis import mqr_jepa_cube_confirmed as gate


class CubeGateTests(unittest.TestCase):
    def case(self, local: bool) -> tuple:
        names = ["direct", *(f"arm_{i}" for i in range(15 if local else 10))]
        control = {name:dict(first="direct") for name in names}
        stages = {"first" if local else "origin":{}}
        stages["direct"] = dict(saved=dict(log=dict(slots=[3, 8]), arrays=dict.fromkeys(["live", *names])))
        if local:
            control.update({"local_"+k:dict(first="direct") for k in names[:5]})
            stages["sensor_direct"] = dict(saved=dict(log=dict(slots=[3,8], changed=[False]*2,
                                                               reused=True), arrays={}))
        return control,stages

    def test_sensor_reuse_only_when_identical(self):
        control, stages = self.case(True)
        labels, calls, reuse = gate.expected("temporal_world", control, stages)
        self.assertEqual((len(labels), calls, len(reuse)), (16, [100,2], 5))
        sensor = stages["sensor_direct"]["saved"]
        sensor["log"]["changed"][1] = True
        with self.assertRaises(ValueError):
            gate.expected("temporal_world", control, stages)
        sensor["log"]["reused"] = False
        sensor["arrays"] = dict.fromkeys(["live", *reuse])
        labels, calls, reuse = gate.expected("temporal_world", control, stages)
        self.assertEqual((len(labels), calls, reuse), (21, [100,2,2], set()))

    def test_every_e5_branch_required(self):
        control, stages = self.case(False)
        self.assertEqual(len(gate.expected("e5_study", control, stages)[0]), 11)
        del stages["direct"]["saved"]["arrays"]["arm_9"]
        with self.assertRaises(ValueError):
            gate.expected("e5_study", control, stages)

    def test_slots_cannot_repeat(self):
        control, stages = self.case(False)
        stages["direct"]["saved"]["log"]["slots"] = [3,3]
        with self.assertRaises(ValueError):
            gate.expected("e5_study", control, stages)

    def test_model_invocations_bind_both_arrays(self):
        def sample(n, z, u):
            return dict(saved=dict(log=dict(slots=list(range(n))),
                                   arrays=dict(live=dict(seen=z,nominal=u))))
        stages = dict(origin=sample(100,"a","b"),direct=sample(1,"c","d"),none=sample(0,None,None))
        expected = [(100,"a","b"),(1,"c","d")]
        self.assertEqual(gate.signatures("e5_study",stages,None),expected)
        del stages["origin"]
        self.assertEqual(gate.signatures("temporal_world",stages,("a","b")),expected)
        stages["direct"] = sample(1,"a","d")
        self.assertNotEqual(gate.signatures("temporal_world",stages,("a","b")),expected)

    def test_audit_alone_does_not_release_table(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            name = "temporal_world"
            home = folder/name
            home.mkdir()
            for prefix in ("audit-cube","physics","confirmed"):
                p = (folder if prefix=="audit-cube" else home)/(prefix+".json")
                p.write_text("{}")
                sig = gate.sha(p) if prefix!="confirmed" else "stale"
                p.with_suffix(".verified.json").write_text(json.dumps({"record":sig}))
            with patch.object(gate.g, "OUT", folder), patch.object(gate.g, "folders", return_value=(folder,None)), \
                    patch.object(gate.g.checker, "aggregate") as submit:
                with self.assertRaisesRegex(ValueError, "Unsigned"):
                    gate.aggregate(name, False)
                submit.assert_not_called()


if __name__=="__main__":
    unittest.main()
