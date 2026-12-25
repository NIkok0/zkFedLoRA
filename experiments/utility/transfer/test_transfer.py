import unittest
from federate import *
from paired import order

class Boundaries(unittest.TestCase):
    def test_both_limits(self):
        for d in (64,128,256):
            target=np.zeros((d,d))
            pair=(torch.zeros(d,2,dtype=torch.double),torch.zeros(2,d,dtype=torch.double))
            x=np.zeros((8,d),np.int64)
            for magnitude in ((2<<32)//500,(2<<32)//500+1):
                target[0,0]=magnitude/(2<<32)
                self.assertEqual(check(target,pair,1<<47,x)['ok'],magnitude==(2<<32)//500)
            x[0,0]=1<<24
            target[0,0]=.0015
            target=np.rint(target*(2<<32))/(2<<32)
            z=check(target,pair,1<<47,x)
            self.assertFalse(z['ok'])
            self.assertLess(z['param'],.002)
            self.assertGreater(z['act'],.002)
    def test_order(self):
        for s in (33401,33402,33403):
            self.assertEqual(order(s,1,K[0]),order(s,2,K[0])[::-1])
            self.assertEqual(order(s,1,K[0]),order(s,1,K[1])[::-1])
if __name__=='__main__':unittest.main()
