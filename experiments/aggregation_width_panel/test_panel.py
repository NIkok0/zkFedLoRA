import unittest
from pathlib import Path

from collect import constraints, read, summarize

BASE = Path(__file__).resolve().parent


class PanelTests(unittest.TestCase):
    def test_counts(self):
        raw = read(BASE/"grid.csv")
        counts, cases = constraints(raw)
        self.assertEqual(len(counts), 72)
        self.assertEqual(len(cases), 24)
        with self.assertRaises(ValueError):
            constraints(raw + raw[:1])
        sample = next(x for x in raw if x["mode"] == "dense")
        sample["constraints"] = str(int(sample["constraints"])+1)
        with self.assertRaises(ValueError):
            constraints(raw)

    def test_complete_trials(self):
        counts, _ = constraints(read(BASE/"grid.csv"))
        data = read(BASE/"fixtures.csv")
        trials = read(BASE/"trials.csv")
        self.assertEqual(len(summarize(data, trials, counts)), 12)
        with self.assertRaises(ValueError):
            summarize(data, trials[1:], counts)
        data[0]["lower"] = data[0]["threshold"]
        with self.assertRaises(ValueError):
            summarize(data, trials, counts)

    def test_recheck_coverage(self):
        trial_rows = read(BASE/"trials.csv")
        checks = read(BASE/"recheck.csv")
        def key(r):
            return tuple(r[k] for k in ("width", "rank", "clients", "mode", "trial"))
        self.assertEqual(len(checks), 36)
        self.assertEqual({key(r) for r in checks}, {key(r) for r in trial_rows})
        self.assertEqual(len({r["proof_sha256"] for r in checks}), 36)
        self.assertEqual(len({r["vk_sha256"] for r in checks}), 12)
        self.assertTrue(all(r["verified"] == r["below_rejected"] == "1" for r in checks))

    def test_previous_64(self):
        counts, _ = constraints(read(BASE/"grid.csv"))
        old = read(BASE.parent/"results/tinystories_aggregation_scaling/constraints.csv")
        for r in old:
            s = (64, int(r["rank"]), int(r["clients"]))
            if (s, "dense") in counts:
                self.assertEqual(counts[s, "dense"], int(r["dense_constraints"]))
                self.assertEqual(counts[s, "low-rank"], int(r["gram_constraints"]))


if __name__ == "__main__":
    unittest.main()
