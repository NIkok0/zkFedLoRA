import csv
import unittest

import numpy as np

from constrained import BASE
from scale import SCALES, anchor
from scale_stats import load, summarize


class ScaleTest(unittest.TestCase):
    def test_dyadic_grid(self):
        rng = np.random.default_rng(326)
        b,a = anchor(rng.normal(size=(64,4)), rng.normal(size=(4,64)))
        base = b@a
        for t in SCALES:
            left, right = b*t*65536, a/t*65536
            np.testing.assert_array_equal(left,np.rint(left))
            np.testing.assert_array_equal(right,np.rint(right))
            np.testing.assert_array_equal(left@right,base*65536**2)

    def test_gradient_law_and_summary(self):
        rows = load(BASE)
        for (s,n,k,t),r in rows.items():
            base = rows[s,n,k,1.]
            np.testing.assert_allclose([r['grad_a'],r['grad_b']],
                [base['grad_a']*t,base['grad_b']/t],rtol=1e-10,atol=1e-12)
        with (BASE/'scale_summary.csv').open() as f:
            for actual, expected in zip(summarize(rows),list(csv.reader(f))[1:],strict=True):
                self.assertEqual(actual[0],expected[0])
                np.testing.assert_allclose(actual[1:],np.array(expected[1:],float),rtol=1e-9,atol=1e-14)
