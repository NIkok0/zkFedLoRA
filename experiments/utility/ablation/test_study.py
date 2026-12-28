import unittest
import numpy as np
from numerics import errors,sketch,candidates,passes

class Checks(unittest.TestCase):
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
            z=candidates(y,total,4,(1<<47,np.zeros((8,64),np.int64)),r)
            self.assertEqual(passes(z['dual'][1]),r==9)
if __name__=='__main__':unittest.main()
