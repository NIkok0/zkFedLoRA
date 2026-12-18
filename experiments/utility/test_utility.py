import unittest

import numpy as np

from analyze import interval, rho, decisions, selections, METHODS, SCORES


class UtilityTest(unittest.TestCase):
    def test_tied_ranks(self):
        self.assertAlmostEqual(rho([0, 0, 1], [1, 2, 3]), np.sqrt(3) / 2)
        self.assertAlmostEqual(rho([2, 1, 3], [2, 3, 1]), -1)
        self.assertTrue(np.isnan(rho([0, 0], [1, 2])))

    def test_equal_seed_weights(self):
        size, avg, _, _ = interval([(1, 0), (1, 0), (2, 1)])
        self.assertEqual((size, avg), (2, .5))

    def test_selector_respects_bound_without_using_labels(self):
        menu = {m: dict.fromkeys(SCORES, i) for i, m in enumerate(METHODS)}
        for i, m in enumerate(METHODS):
            menu[m].update(within_bound=i > 0, kl=10-i, abs_delta_nll=1, delta_nll=-1)
        groups = {(1, 1, 'v_proj'): menu}
        rows = list(selections(groups))
        self.assertEqual([r[6] for r in rows], ['factor'] * 4 + ['balanced'] * 4)
        menu['balanced']['activation'] = -1
        results = list(decisions(groups))
        self.assertEqual(results[0][4:8], (1, 1, 0, 0))
        self.assertEqual(results[9][4:8], (1, 0, 1, 0))
