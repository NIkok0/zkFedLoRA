import unittest
import numpy as np
from paired import pad,order,SEEDS,CAP,LAYERS


class Padding(unittest.TestCase):
    def test_products(self):
        rng=np.random.default_rng(324)
        for c in (9,10):
            for r in range(8,c+1):
                a=rng.integers(-30000,30000,(r,64))
                b=rng.integers(-30000,30000,(64,r))
                w=pad(dict(a=a.ravel().tolist(),b=b.ravel().tolist()),r,c)
                x=np.array(w['a']).reshape(c,64)
                y=np.array(w['b']).reshape(64,c)
                np.testing.assert_array_equal(x[:r],a)
                np.testing.assert_array_equal(y[:,:r],b)
                self.assertFalse(x[r:].any() or y[:,r:].any())
                np.testing.assert_array_equal(y@x,b@a)

    def test_bad_shapes(self):
        for r,c in [(10,9),(8,9),(7,10),(9,11)]:
            with self.assertRaises(ValueError):
                pad(dict(a=[],b=[]),r,c)

    def test_order(self):
        for seed in SEEDS:
            for p in CAP:
                for n in range(1,5):
                    self.assertEqual(order(seed,p,n,LAYERS[0]),order(seed,p,n,LAYERS[1])[::-1])


if __name__=='__main__':
    unittest.main()
