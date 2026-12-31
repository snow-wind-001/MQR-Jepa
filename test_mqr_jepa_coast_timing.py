"""Receiver timing must stop when the final live slot terminates."""
import unittest

from analysis.mqr_jepa_coast_timing import paired_times, summarize


class LiveTimeTests(unittest.TestCase):
    def test_cancel_unused_suffix(self):
        first = dict(slots=list(range(100)))
        x = dict(direct_ms=2., coast_ms=3., fifo_ns=[360]*25)
        for tail in (25, 26, 35, 50):
            t = dict(live_steps=[tail]+[25]*99, primitive_steps=tail, updates=[first])
            log = [x]
            if tail > 25:
                t["updates"].append(dict(slots=[0]))
                log.append(dict(x, fifo_ns=[520]*(tail-25)))
            actual = paired_times("e1", t, log)
            self.assertEqual(summarize(actual)["fifo_us"]["n"], tail)
            with self.assertRaises(ValueError):
                paired_times("e1", t, log[:-1]+[dict(log[-1], fifo_ns=log[-1]["fifo_ns"]+[1000])])

    def test_reject_changed_slot_or_missing_timer(self):
        row = dict(slots=list(range(100)))
        t = dict(live_steps=[25]*100, primitive_steps=25, updates=[row])
        log = dict(forward_ms=2., extra_ms=1., coast_ms=1., fifo_ns=[1000]*25)
        self.assertEqual(paired_times("e5", t, [log])[0]["direct_ms"], 3)
        for invalid in (dict(log, coast_ms=float('nan')), dict(log, fifo_ns=[0]*25)):
            with self.assertRaises(ValueError):
                paired_times("e5", t, [invalid])
        row["slots"].reverse()
        with self.assertRaises(ValueError):
            paired_times("e5", t, [log])


if __name__ == "__main__":
    unittest.main()
