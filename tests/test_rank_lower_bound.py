from unittest import TestCase

import numpy as np

from zkfedlora.rank_lower_bound import verify_bound, propose_bound, verify_dominance


class RankBoundTests(TestCase):
    def test_tail_can_require_two_terms(self):
        target = np.diag([100, 9, 8]).tolist()
        witness = propose_bound(target, 1, 100)
        self.assertEqual(len(witness["bounds"]), 2)
        self.assertLess(verify_bound(target, 1, 100, witness), 145)
        with self.assertRaises(ValueError):
            verify_bound(target, 1, 145, witness)

    def test_nonorthogonal_and_large_integers(self):
        target = [[2**90, 0], [0, 2**70]]
        witness = dict(columns=[[1, 1], [0, 1]], bounds=[2**140-1])
        self.assertEqual(verify_bound(target, 1, 1, witness), 2**140-1)
        witness["bounds"][0] += 1
        with self.assertRaises(ValueError):
            verify_bound(target, 1, 1, witness)

    def test_forged_and_degenerate(self):
        target = [[7, 0], [0, 3]]
        for witness in (dict(columns=[[1, 1], [0, 0]], bounds=[5]),
                        dict(columns=[[1, 0], [0, 1]], bounds=[10]),
                        dict(columns=[[1, 0], [0, 1]], bounds=[8.0]),
                        dict(columns=[[1, 0], [0, 1]], bounds=[5, 6])):
            with self.assertRaises(ValueError):
                verify_bound(target, 1, 4, witness)

    def test_dominance_requires_full_rank_and_strict_margin(self):
        factors = [([[7], [0]], [[1, 0]]), ([[0], [3]], [[0, 1]])]
        witness = dict(columns=[[1, 0], [0, 1]], bounds=[8])
        self.assertEqual(verify_dominance(factors, 1, 7, witness), 8)
        for changed in (factors[:1], factors[1:], [([[0], [0]], [[0, 0]])]):
            with self.assertRaises(ValueError):
                verify_dominance(changed, 1, 7, witness)
        for bad in (dict(witness, bounds=[9]), dict(witness, bounds=[7]),
                    dict(witness, columns=[[1, 1], [0, 0]])):
            with self.assertRaises(ValueError):
                verify_dominance(factors, 1, 7, bad)

    def test_dominance_against_exact_check(self):
        rng = np.random.default_rng(20261214)
        for _ in range(40):
            pairs = [(rng.integers(-10, 11, size=(4, 1)).tolist(),
                      rng.integers(-10, 11, size=(1, 4)).tolist()) for _ in range(3)]
            m = sum(np.array(b) @ a for b, a in pairs)
            q = np.rint(np.linalg.svd(m)[2][:2].T*1024).astype(int).tolist()
            witness = dict(columns=q, bounds=[1])
            try:
                verify_dominance(pairs, 1, 0, witness)
            except ValueError:
                continue
            self.assertEqual(verify_bound(m.tolist(), 1, 0, witness), 1)

    def test_keep_rank_separates_client_and_excluded_rank(self):
        factors = [([[7, 0], [0, 3]], [[1, 0], [0, 1]])]
        witness = dict(columns=[[1, 0], [0, 1]], bounds=[8])
        self.assertEqual(verify_dominance(factors, 1, 7, witness, client_rank=2), 8)
        with self.assertRaises(ValueError):
            verify_dominance(factors, 1, 7, witness, client_rank=1)

    def test_prefix_bounds_and_inactive_terms(self):
        from zkfedlora.rank_lower_bound import prefix_bounds
        target = np.diag([100, 9, 8]).tolist()
        factors = [(target, np.eye(3, dtype=int).tolist())]
        for balance in (True, False):
            w = prefix_bounds(target, 2, 2, 25, balance=balance)
            self.assertEqual(w["bounds"], [80, 63])
            self.assertEqual(verify_dominance(factors, 1, 142, w, client_rank=3), 143)
            with self.assertRaises(ValueError):
                verify_dominance(factors, 1, 143, w, client_rank=3)
            w["bounds"][1] = 0
            for row in w["columns"]:
                row[2] = 0
            self.assertEqual(verify_dominance(factors, 1, 79, w, client_rank=3), 80)
        with self.assertRaises(ValueError):
            prefix_bounds(target, 2, 2, 26)

    def test_selection_strict_cutoffs(self):
        from zkfedlora.rank_lower_bound import select_certificate
        m = (np.eye(10, dtype=int)*10).tolist()
        factors = [(m, np.eye(10, dtype=int).tolist())]
        for threshold, n in [(296, 3), (297, 6), (594, 9)]:
            w = select_certificate(m, factors, 2, threshold, 10)
            self.assertEqual(len(w["bounds"]), n)
        self.assertIsNone(select_certificate(m, factors, 2, 891, 10))
        with self.assertRaises(ValueError):
            select_certificate(m, [(m, np.zeros((10, 10), dtype=int).tolist())], 2, 1, 10)
