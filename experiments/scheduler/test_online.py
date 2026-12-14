import itertools
import unittest

from online import Online
from online_replay import optimal, bill, compatible, replay
from schedule import fit, traces


class OnlineTests(unittest.TestCase):
    def setUp(self):
        self.p = fit(traces())

    def test_feedback_order(self):
        a = Online(self.p,4096,1)
        with self.assertRaises(ValueError):
            a.observe(1,10)
        self.assertEqual(a.select(),'tree1')
        with self.assertRaises(ValueError):
            a.select()
        with self.assertRaises(ValueError):
            a.observe(float('nan'),10)
        a.observe(20,1000)
        self.assertAlmostEqual(a.costs['tree1']['latency'],(self.p['tree1']['latency']+20)/2)
        self.assertEqual(a.costs['tree2'],self.p['tree2'])
        with self.assertRaises(ValueError):
            a.select()

    def test_switch_cost_and_confirmation(self):
        for n,k,expected in [(2,1,'tree1'),(8,1,'tree2'),(8,2,'tree1')]:
            a = Online(self.p,4096,n,confirmations=k)
            self.assertEqual(a.select(),'tree1')
            a.observe(30,1000)
            self.assertEqual(a.select(),expected)

    def test_memory(self):
        a = Online(self.p,4096,8,confirmations=2)
        a.select()
        a.observe(10,4096*1024)
        self.assertEqual(a.select(),'tree2')
        a.observe(10,4096*1024)
        with self.assertRaises(ValueError):
            a.select()

    def test_family_lock(self):
        a = Online(self.p,8192,32)
        self.assertEqual(a.select(),'flat')
        a.observe(500,1024)
        self.assertEqual(a.select(),'flat')

    def test_oracle(self):
        c = dict(tree1=[1,10,10,1],tree2=[9,1,1,9],flat=[1,2,2,3])
        l = dict(tree1=1,tree2=1,flat=3)
        allowed = [x for x in itertools.product(c,repeat=4)
                   if all(compatible(a,b) for a,b in zip(x,x[1:]))]
        self.assertEqual(optimal(c,l),min((bill(x,c,l),x) for x in allowed))

    def test_stress(self):
        data = {(r['scenario'],r['policy']):r for r in replay() if r['mib']==4096}
        self.assertEqual(data['single_spike','confirm2']['switches'],0)
        self.assertEqual(data['persistent','confirm2']['switches'],1)
        self.assertLess(data['persistent','online']['total_s'],data['persistent','static']['total_s'])


if __name__=='__main__':
    unittest.main()
