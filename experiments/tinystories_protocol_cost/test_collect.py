"""Regression checks for the committed public results. No keys or model required."""
import unittest
from pathlib import Path

from collect import accounting, read, timings

BASE = Path(__file__).resolve().parent


class CostTests(unittest.TestCase):
    def test_paired(self):
        rows = read(BASE/"paired.csv")
        self.assertEqual(len(timings(rows)), 12)
        for r in rows:
            expected = {"dense": 0, "gram": 0, "minimum": 3, "short": 2 if r["round"] == "1" else 1}
            self.assertEqual(int(r["terms"]), expected[r["mode"]])
        with self.assertRaises(ValueError):
            timings(rows[:-1])
        rows[0]["plan_hash"] = "different"
        with self.assertRaises(ValueError):
            timings(rows)

    def test_strict_lower(self):
        rows = read(BASE/"paired.csv")
        joint = next(r for r in rows if r["mode"] == "short")
        joint["lower"] = joint["threshold"]
        with self.assertRaises(ValueError):
            timings(rows)

    def test_payload(self):
        rows = read(BASE/"payloads.csv")
        results = accounting(rows)
        self.assertEqual(len(results), 12)
        rows[0]["publication"] = "1"
        with self.assertRaises(ValueError):
            accounting(rows)

    def test_fixed8_trace(self):
        trace = read(BASE.parent/"tinystories_dynamic_loop/fixed8.csv")
        fixed = read(BASE/"verified_rounds.csv")
        self.assertEqual(len(fixed), 16)
        for r in fixed:
            ref = trace[int(r["round"])-1]
            self.assertEqual(r["seed"], ref["seed"])
            self.assertEqual(r["raw_squared_residual"], ref[r["layer"].split("_")[0]+"_sse"])
            self.assertAlmostEqual(float(r["joint_nll"]), float(ref["heldout_nll"]), places=12)
        self.assertEqual(sum(int(r["verified_steps"]) for r in fixed), 128)
        self.assertEqual({row["accepted"] for row in read(BASE/"chain_audit.csv")}, {"1"})


if __name__ == "__main__":
    unittest.main()
