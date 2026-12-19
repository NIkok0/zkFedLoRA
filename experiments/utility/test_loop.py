import csv
import unittest

import numpy as np

from closed_loop import balance, min_rank, refresh
from constrained import BASE
from loop_stats import load, summary, paired


class LoopTest(unittest.TestCase):
    def test_rank_floor(self):
        t = np.diag([4., 3., 2., 1.])
        self.assertEqual(min_rank(t, 1.), 3)
        self.assertEqual(min_rank(t, 2.3), 2)
        self.assertEqual(min_rank(t, 0), 4)
        self.assertEqual(min_rank(t, 6), 0)

    def test_product_preserved_before_quantization(self):
        rng = np.random.default_rng(324)
        b = rng.normal(size=(64, 4))
        a = rng.normal(size=(4, 64))
        u, v = balance(b, a)
        np.testing.assert_allclose(b@a, u@v, atol=1e-12)
        np.testing.assert_allclose(u.T@u, v@v.T, atol=1e-12)

    def test_calibration_schedule(self):
        for g, count in [('factor',0),('balanced',0),('full',16),('refresh',16),
                         ('hybrid',9),('frozen',2),('rebalance',9)]:
            self.assertEqual(sum(refresh(g,k,n) for k in ('out_proj','v_proj')
                                 for n in range(1,9)), count)

    def test_test_set(self):
        def rows(path):
            with path.open() as f:
                return list(csv.DictReader(f))
        test = rows(BASE/'loop_windows.csv')
        old = rows(BASE/'fresh_windows.csv')+rows(BASE.parent/'tinystories_alignment_long_horizon/data_windows.csv')
        self.assertEqual(len(test), 64)
        for col in ('dataset_row','window_sha256'):
            unique = {r[col] for r in test}
            self.assertEqual(len(unique), 64)
            self.assertTrue(unique.isdisjoint(r[col] for r in old))

    def test_historical_runs(self):
        data = load(BASE)
        for (seed,g), run in data.items():
            if g == 'hybrid':
                self.assertEqual([r['end_id'] for r in run], [r['end_id'] for r in data[seed,'refresh']])
        for file, rows, start in [('loop_summary.csv',summary(data),1), ('loop_pairs.csv',paired(data),3)]:
            with (BASE/file).open() as f:
                saved = list(csv.reader(f))[1:]
            for r, s in zip(rows, saved, strict=True):
                self.assertEqual(list(r[:start]), s[:start])
                np.testing.assert_allclose(r[start:], np.array(s[start:], float), rtol=1e-9, atol=1e-14)
