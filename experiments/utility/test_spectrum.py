import unittest

import numpy as np

from spectrum import MODES, sketches
from spectrum_stats import retention


class SpectrumTest(unittest.TestCase):
    def test_isotropic_tail_and_trace(self):
        c = np.diag(np.arange(1., 65.))
        proxies = dict(sketches(c))
        self.assertEqual(tuple(proxies), MODES)
        np.testing.assert_allclose(proxies['low1'], np.diag([32.]*63+[64.]))
        for p in proxies.values():
            self.assertAlmostEqual(np.trace(p), np.trace(c))
            self.assertGreaterEqual(np.linalg.eigvalsh(p).min(), 0)

    def test_low_rank_plus_isotropic_noise(self):
        rng = np.random.default_rng(322)
        x = rng.normal(size=(64, 4))
        c = x @ x.T + .2*np.eye(64)
        approx = dict(sketches(c))
        np.testing.assert_allclose(approx['low4'], c, atol=1e-12)
        np.testing.assert_allclose(approx['diagonal'], np.diag(c.diagonal()))
        self.assertFalse(np.allclose(approx['low2'], c))

    def test_retention(self):
        np.testing.assert_allclose(retention([1, 1, 2], [3, 5, 3], [1, 1, 1], [2, 3, 2]),
                                   [.5, .5, .5])
        with self.assertRaises(ValueError):
            retention([1], [1], [1], [1])

    def test_archived_results(self):
        import csv
        from constrained import BASE
        from spectrum_stats import load, summarize
        groups = load(BASE)
        with (BASE/'constrained.csv').open() as f:
            prior = {(int(r['seed']), int(r['round']), r['layer']): r for r in csv.DictReader(f)
                     if r['choice'] != 'infeasible'}
        self.assertEqual(set(groups), set(prior))
        for key, group in groups.items():
            for metric in ('activation', 'kl', 'delta_nll', 'frobenius'):
                np.testing.assert_allclose(group['full'][metric], float(prior[key][metric]),
                                           rtol=1e-9, atol=1e-15)
        with (BASE/'energy.csv').open() as f:
            rows = list(csv.reader(f))[1:]
        self.assertEqual(len(rows), 48)
        for row in rows:
            values = list(map(float, row[3:]))
            self.assertEqual(values, sorted(values))
            self.assertTrue(0 < values[0] <= values[-1] <= 1)
        with (BASE/'spectrum_summary.csv').open() as f:
            archived = list(csv.reader(f))[1:]
        for actual, expected in zip(summarize(groups), archived, strict=True):
            self.assertEqual(actual[:2], tuple(expected[:2]))
            np.testing.assert_allclose(actual[2:], np.array(expected[2:], dtype=float),
                                       rtol=1e-9, atol=1e-15)
