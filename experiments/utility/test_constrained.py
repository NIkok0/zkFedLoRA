import unittest

import numpy as np

from constrained import residual, search


class SearchTest(unittest.TestCase):
    def test_integer_grid_and_large_square(self):
        self.assertEqual(residual(np.array([2**32, -1.]), 1), 2**64+1)
        with self.assertRaises(ValueError):
            residual(np.array([.1]), 4)

    def test_discrete_boundary(self):
        target = np.zeros((2, 2))
        c = np.diag([100., 1.])
        candidates = iter([np.diag([0., 3.]), np.diag([0., 2.])] + [np.eye(2)*5]*79)
        result = search(target, c, [('fallback', np.diag([1., 0.]))],
                        lambda t, m: next(candidates), 1, 4)
        self.assertEqual((result[0], result[2]), (4, 4))

    def test_no_solution(self):
        self.assertIsNone(search(np.zeros((2, 2)), np.eye(2), [],
                                 lambda t, c: np.eye(2), 1, 1))
