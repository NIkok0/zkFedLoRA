import unittest
from run_hybrid import route
from plan import CAP, fit


class TestHybrid(unittest.TestCase):
    def test_routes(self):
        for policy,h in CAP.items():
            for i in range(8,h+1):
                for j in range(8,h+1):
                    self.assertEqual(route(policy,'single',11,i,j),h)
                    self.assertEqual(route(policy,'hybrid',4,i,j),h)
                    self.assertEqual(route(policy,'hybrid',11,i,j),max(i,j,h-1))
            with self.assertRaises(ValueError):
                route(policy,'hybrid',11,h+1,h)

    def test_frozen(self):
        plans=fit()
        for p,expected in [('dual',(0,9)),('svd',(11,9))]:
            best=min((r for r in plans if r['policy']==p),key=lambda r:r['score_s'])
            self.assertEqual((best['extra'],best['small']),expected)

if __name__=='__main__':
    unittest.main()
