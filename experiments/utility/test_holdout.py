import unittest

from activation_stats import BASE, records
from holdout import DETAIL, SUMMARY, evaluate, passed, sensitivity, validate


class Holdout(unittest.TestCase):
    def setUp(self):
        self.rows = records(BASE/'holdout_raw.csv')

    def test_archives(self):
        self.assertEqual(len(self.rows),84)
        shapes,summary = evaluate(self.rows)
        for name,header,rows in [('shapes',DETAIL,shapes),('summary',SUMMARY,summary),
                                 ('sensitivity',['dropped_trial',*SUMMARY],sensitivity(self.rows))]:
            stored = records(BASE/f'holdout_{name}.csv')
            for a,b in zip(rows,stored,strict=True):
                self.assertEqual(list(b),header)
                self.assertEqual(list(map(str,a)),list(b.values()))

    def test_integrity(self):
        for bad in (self.rows[:-1],self.rows+[self.rows[-1]],self.rows[:1]+self.rows,
                    self.rows[1::-1]+self.rows[2:]):
            with self.assertRaises(ValueError):
                validate(bad)
        for k,v in [('prove_ms','nan'),('verify_ms','inf'),('domain','1'),
                    ('constraints','180544'),('proof_bytes','197'),('trial','2')]:
            with self.subTest(field=k),self.assertRaises(ValueError):
                validate(self.rows[:3]+[dict(self.rows[3],**{k:v})]+self.rows[4:])

    def test_exclusions(self):
        for trial,drop in [('0',None),('3',3)]:
            changed = [dict(r,prove_ms='1') if r['trial']==trial else r for r in self.rows]
            self.assertEqual(evaluate(self.rows,drop),evaluate(changed,drop))
        with self.assertRaises(ValueError):
            evaluate(self.rows,0)

    def test_rule_and_regret(self):
        synthetic = [dict(r,prove_ms='100' if r['mode']=='dense' else '110') for r in self.rows]
        shapes,summary = evaluate(synthetic)
        for row in shapes:
            s = dict(zip(DETAIL,row))
            choice = 'dense' if s['dense_domain']<s['shared_domain'] else 'shared'
            self.assertEqual(s['fft'],choice)
            self.assertAlmostEqual(s['fft_regret'],0 if choice=='dense' else 0.1)
        self.assertEqual(summary[0][1],6)
        self.assertEqual(summary[0][5],3600)

    def test_thresholds(self):
        self.assertTrue(passed(.049,.149))
        self.assertFalse(passed(.05,.149))
        self.assertFalse(passed(.049,.15))
