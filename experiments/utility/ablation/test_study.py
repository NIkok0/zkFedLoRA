from math import isqrt
import unittest
import numpy as np
from numerics import errors,sketch,candidates,passes,integer_scores,_select

class Checks(unittest.TestCase):
    def test_near_threshold_tie(self):
        # Consecutive squared residuals at n=11 both display as 0.002 in binary64.
        n, t = 11, 1 << 47
        x = np.zeros((8, 64), np.int64)
        e = np.zeros((64, 64), np.int64)
        remainder = (n * 2**32)**2 // 500**2
        i = 0
        while remainder:
            v = isqrt(remainder)
            e[0, i] = v
            remainder -= v * v
            i += 1
        options = []
        for extra in (1, 0):
            e[1, 0] = extra
            kp, ka, den = integer_scores(e, n, t, x)
            self.assertEqual(kp, ka)
            report = errors(e, n, t, x)
            self.assertEqual((report['p'], report['a']), (.002, .002))
            self.assertEqual(passes(report), extra == 0)
            self.assertEqual(max(kp, ka) * 500**2 <= den, extra == 0)
            options.append((extra, report, kp, ka))
        for ranking, expected in [('legacy', 1), ('integer', 0)]:
            choices = _select(options, ranking)
            self.assertEqual([item[0] for item in choices.values()], [expected] * 3)

    def test_exact_choices_and_stable_ties(self):
        choices = _select([('p', {}, 1, 5), ('a', {}, 4, 1),
                           ('joint', {}, 2, 3), ('tie', {}, 3, 2)], 'integer')
        self.assertEqual({k: v[0] for k, v in choices.items()},
                         {'param': 'p', 'act': 'a', 'dual': 'joint'})
        with self.assertRaises(ValueError):
            candidates(None, None, 4, None, 8, ranking='invalid')

    def test_common_denominator_and_overflow(self):
        e = np.zeros((128, 128), np.int64)
        x = np.zeros((8, 128), np.int64)
        e[0, 0], x[0, 0] = 1 << 36, 1 << 24
        kp, ka, den = integer_scores(e, 2, 0, x)
        self.assertEqual((kp, ka, den), (1 << 120, 1 << 127, 1 << 114))
        with self.assertRaises(ValueError):
            integer_scores(e, 2, 0, np.zeros_like(x))

    def test_limits(self):
        x=np.zeros((8,64),np.int64)
        x[0,0]=1<<24
        for n in [4,11]:
            for idx,v,expected in [(0,0,(True,True)),(0,.0016,(True,False)),
                                   (1,.00201,(False,True)),(0,.0021,(False,False))]:
                e=np.zeros((64,64),object)
                e[idx,0]=round(v*n*2**32)
                z=errors(e,n,1<<47,x)
                self.assertEqual((z['pass_p'],z['pass_a']),expected)
            x0=np.zeros_like(x)
            den=n*2**32
            for t in (den//500,den//500+1):
                e=np.zeros((64,64),object)
                e[0,0]=t
                self.assertEqual(passes(errors(e,n,1<<47,x0)),t==den//500)
    def test_metric(self):
        rng=np.random.default_rng(61)
        t,x=sketch(rng.normal(size=(512,64)))
        e=rng.integers(-1000000,1000000,(64,64))
        z=errors(e.astype(object),11,t,x)
        g=np.eye(64)*t+x.astype(float).T@x
        g*=64/np.trace(g)
        r=e/(11*2**32)
        self.assertAlmostEqual(z['a'],np.sqrt((r*(g@r)).sum()),14)
    def test_projection(self):
        y=np.diag([.0625]*8+[.003]+[0.]*55)
        total=np.rint(y*4*2**32).astype(np.int64).astype(object)
        for r in [8,9]:
            args=(y,total,4,(1<<47,np.zeros((8,64),np.int64)),r)
            z=candidates(*args)
            self.assertEqual(z, candidates(*args, ranking='legacy'))
            self.assertEqual(z, candidates(*args, ranking='integer'))
            self.assertEqual(passes(z['dual'][1]),r==9)
if __name__=='__main__':unittest.main()
