"""Only full, paired native Cube audits may enter a score grid."""
import unittest
from analysis import mqr_jepa_cube_receipts as receipt


class TestSupplement(unittest.TestCase):
    def test_failed_single_or_pilot_audit_is_rejected(self):
        m = receipt.reset
        names = ["analysis/mqr_jepa_temporal_prefix.py", "analysis/mqr_jepa_cube_replay.py",
                 "experiments/mqr_jepa_cube_reset.py", "analysis/mqr_jepa_cube_replay_protocol.md",
                 "test_mqr_jepa_cube_replay.py"]
        proof = dict(code={n: m.sha(receipt.ROOT/n) for n in names}, failure=m.FAILED,
                     rule=m.cube.RULE, draw=11, command=[names[0], "--scope", "cube"],
                     trace=dict(resets=900, states="0"*64))
        success = "Verified independent Cube reset sequence temporal_prefix 900\n"
        receipt.inspect("temporal_prefix", proof, success*2, None)
        for log in (success, success*3, success*2+"Traceback ("):
            with self.assertRaises(ValueError):
                receipt.inspect("temporal_prefix", proof, log, None)
        for bad in (["--pilot", "0"], ["--pilot=1"], ["--pilot"]):
            with self.assertRaises(ValueError):
                receipt.inspect("temporal_prefix", dict(proof, command=proof["command"]+bad), success*2, None)


if __name__ == "__main__":
    unittest.main()
