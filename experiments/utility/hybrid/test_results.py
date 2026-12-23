import unittest
from results import threshold,price


class Analysis(unittest.TestCase):
    def test_strict(self):
        self.assertIsNone(threshold(4,-.1))
        self.assertIsNone(threshold(4,0))
        self.assertEqual(threshold(4,2),3)
        self.assertEqual(threshold(4,2.01),2)

    def test_pair(self):
        a,b,c=[dict(gen=t,verify=1,clients=11,ci=i) for t,i in [(2000,10),(4000,10),(500,9)]]
        self.assertEqual(price([a],[b]),price([b],[a]))
        self.assertAlmostEqual(price([a],[c])[0]-price([c],[a])[0],1.5)


if __name__=='__main__':
    unittest.main()
