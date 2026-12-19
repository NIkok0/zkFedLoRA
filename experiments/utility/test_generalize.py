import csv
import unittest

import numpy as np

from constrained import BASE
from generalize import MODES, SPLITS, conditions, random_axes
from generalize_stats import load, summarize


class GeneralizationTest(unittest.TestCase):
    def test_rotation_preserves_spectrum(self):
        rng = np.random.default_rng(323)
        c = np.diag(np.arange(1., 65.))
        rotated = random_axes(c, rng)
        np.testing.assert_allclose(np.linalg.eigvalsh(rotated), np.diag(c))
        self.assertFalse(np.allclose(rotated, c))

    def test_reuse_and_nested_sample(self):
        rng = np.random.default_rng(323)
        x = rng.normal(size=(3, 128, 8, 64))
        frozen = {}
        def proxies(x, n):
            return {(s, size, m, p): c for s, size, m, p, c in conditions(x, n, frozen, rng)}
        a = proxies(x, 1)
        x[:, 8:] *= 3
        b = proxies(x, 2)
        self.assertEqual((len(a), len(b)), (57, 69))
        np.testing.assert_array_equal(a['A', 8, 'full', 'fresh'], b['A', 8, 'full', 'fresh'])
        np.testing.assert_array_equal(a['B', 64, 'low8', 'fresh'], b['B', 64, 'low8', 'frozen'])
        self.assertFalse(np.allclose(b['B', 64, 'low8', 'fresh'], b['B', 64, 'low8', 'frozen']))

    def test_window_manifest(self):
        with (BASE/'fresh_windows.csv').open() as f:
            fresh = list(csv.DictReader(f))
        with (BASE.parent/'tinystories_alignment_long_horizon/data_windows.csv').open() as f:
            old = list(csv.DictReader(f))
        for column in ('dataset_row', 'window_sha256'):
            values = {r[column] for r in fresh}
            self.assertEqual(len(values), 448)
            self.assertTrue(values.isdisjoint(r[column] for r in old))
        self.assertEqual([sum(r['split'] == s for r in fresh) for s in ('A','B','C','test')],
                         [128,128,128,64])

    def test_fresh_summary(self):
        data = load(BASE)
        self.assertEqual(len(data), 46)
        for (_, number, layer), rows in data.items():
            if number == 2 and layer == "v_proj":
                for split in SPLITS:
                    for mode in MODES:
                        self.assertEqual(rows[split, 64, mode, "fresh"], rows[split, 64, mode, "frozen"])
        with (BASE/'generalize_summary.csv').open() as f:
            saved = list(csv.reader(f))[1:]
        for r, s in zip(summarize(data), saved, strict=True):
            self.assertEqual(list(map(str, r[:4])), s[:4])
            np.testing.assert_allclose(r[4:], np.array(s[4:], float), rtol=1e-9, atol=1e-15)
