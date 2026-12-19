import csv
import unittest

import numpy as np

from budget import Budget, contract
from budget_stats import combined, comparisons, occupancy, summary
from constrained import BASE


class BudgetTest(unittest.TestCase):
    def test_singular_error(self):
        s = np.arange(10.,0.,-1)
        t = contract(s, 4., .95)
        np.testing.assert_array_equal(t[:4], s[:4])
        self.assertTrue(np.all(t[4:] < s[4:8]))
        self.assertLess(np.linalg.norm(s-np.pad(t,(0,2))),4.)
        np.testing.assert_array_equal(contract(s,1.,.95), s[:8])

    def test_cap_counts_accepted_updates_only(self):
        p = Budget('strong_cap4')
        self.assertFalse(p.allow(False,[1,0]))
        for i in range(4):
            self.assertTrue(p.allow(True,[1,1]))
        self.assertFalse(p.allow(True,[0,1]))
        self.assertTrue(p.allow(True,[0,0]))

    def test_occupancy(self):
        rows = [{'out_rank':4, 'v_rank':r} for r in (4,8,8,4,8)]
        self.assertEqual(occupancy(rows),(3,3,2,1,1,2))

    def test_reports(self):
        data = combined(BASE)
        for file, values, offset in [('summary',summary(data),2), ('pairs',comparisons(data),3)]:
            with (BASE/f'budget_{file}.csv').open() as f:
                saved = list(csv.reader(f))[1:]
            for row, expected in zip(values, saved, strict=True):
                self.assertEqual(list(map(str,row[:offset])),expected[:offset])
                np.testing.assert_allclose(row[offset:],np.array(expected[offset:],float),
                                           rtol=1e-9,atol=1e-14)
