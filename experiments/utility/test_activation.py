import unittest
import numpy as np
from activation_inputs import evaluate,quantize,SCALE
from activation_stats import summary,records,BASE


class ActivationTests(unittest.TestCase):
    def test_two_paths(self):
        rng = np.random.default_rng(331)
        for r,o in ((4,5),(5,6),(6,5)):
            def factors(k):
                return {key:rng.integers(-200,201,size=64*k).tolist() for key in ('a','b')}
            case = dict(clients=[factors(r) for _ in range(4)],candidate=factors(o))
            x = rng.normal(size=(8,64))
            c = x.T@x+np.eye(64)
            _,(p,energy,trace,margin,a,b,bound) = evaluate(case,c)
            self.assertGreater(p,0)
            self.assertGreater(energy,0)
            self.assertLessEqual(abs(a*a-b*b),bound+1e-18)
            self.assertAlmostEqual(a,evaluate(case,2*c)[1][4],places=14)

    def test_isotropic(self):
        tail,x = quantize(np.eye(64))
        self.assertEqual(tail,SCALE**2)
        self.assertFalse(x.any())

    def test_archive(self):
        rows = list(summary(BASE))
        self.assertEqual(len(rows),10)
        for row,stored in zip(rows,records(BASE/'activation_summary.csv'),strict=True):
            self.assertEqual(row[1],stored['mode'])
            np.testing.assert_allclose(row[2:],np.array(list(stored.values())[2:],float))
        for rank in (5,6):
            costs = {r[1]:r[3] for r in rows if r[0]==rank}
            self.assertLess(costs['shared'],costs['separate'])
            self.assertLess(costs['shared'],costs['dense'])
