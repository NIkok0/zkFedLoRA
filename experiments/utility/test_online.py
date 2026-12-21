import unittest

from activation_stats import records,BASE
from online import choose,profiles,check
from online_stats import validate,summary


class OnlineTests(unittest.TestCase):
    def test_dispatch(self):
        costs = profiles()
        self.assertEqual(choose(costs,'legacy',5,4),(5,'private'))
        for r,o in ((4,5),(5,5),(5,6),(6,5)):
            self.assertEqual(choose(costs,'selector',r,o),(max(r,o),'private_joint'))
        costs[5,'private_joint']['domain'] = costs[5,'private']['domain']
        costs[5,'private_joint']['median_prove_ms'] = '2000'
        self.assertEqual(choose(costs,'selector',5,5),(5,'private'))
        for args in (('unknown',5,5),('selector',5,7),('selector',3,6)):
            with self.assertRaises(ValueError):
                choose(costs,*args)

    def test_gate(self):
        good = dict(ok=True,state='state',vk='key',size=196,proof='00'*32)
        check(good,'state','key')
        for name,val in [('ok',False),('state','previous'),('vk','other'),('size',0),('proof','')]:
            with self.assertRaises(ValueError):
                check({**good,name:val},'state','key')

    def test_archive(self):
        rows,runs = records(BASE/'online.csv'),records(BASE/'online_runs.csv')
        for row,stored in zip(summary(rows,runs),records(BASE/'online_summary.csv'),strict=True):
            for x,y in zip(row,stored.values(),strict=True):
                if isinstance(x,float):
                    self.assertAlmostEqual(x,float(y),places=8)
                else:
                    self.assertEqual(str(x),y)
        for name,val in [('commit','01'*32),('end','changed'),('proof',rows[2]['proof']),('gen','nan')]:
            with self.assertRaises(ValueError):
                validate([{**rows[0],name:val}]+rows[1:],runs)

    def test_no_partial_release(self):
        data = records(BASE/'online_negative.csv')
        self.assertEqual([r['policy'] for r in data],['legacy','selector'])
        for r in data:
            self.assertEqual((r['out_ok'],r['v_ok'],r['completed'],r['head']),
                             ('True','False','0','genesis'))
