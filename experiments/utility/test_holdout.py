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


class Disagreement(unittest.TestCase):
    def setUp(self):
        self.rows = records(BASE/'disagreement_raw.csv')

    def test_replay(self):
        shapes,summary = evaluate(self.rows,study='disagreement')
        for name,header,rows in [('shapes',DETAIL,shapes),('summary',SUMMARY,summary),
                                 ('sensitivity',['dropped_trial',*SUMMARY],sensitivity(self.rows,'disagreement'))]:
            for a,b in zip(rows,records(BASE/f'disagreement_{name}.csv'),strict=True):
                self.assertEqual(list(b),header)
                self.assertEqual(list(map(str,a)),list(b.values()))
        self.assertEqual(len(shapes),6)
        self.assertEqual(len(self.rows),84)
        for row in shapes:
            s = dict(zip(DETAIL,row))
            self.assertEqual(s['dense_domain'],s['shared_domain'])
            self.assertEqual((s['arithmetic'],s['fft']),('dense','shared'))
        self.assertEqual(summary[0][1:],summary[2][1:])
        self.assertEqual(summary[1][1:],summary[3][1:])

    def test_frozen_screen(self):
        with self.assertRaises(ValueError):
            validate(self.rows)
        with self.assertRaises(ValueError):
            validate(records(BASE/'holdout_raw.csv'),'disagreement')
        # Even consistent changes within the same FFT domain invalidate the screen.
        shifted = [dict(r,constraints=str(int(r['constraints'])+1)) for r in self.rows]
        with self.assertRaisesRegex(ValueError,'pre-timing screen'):
            validate(shifted,'disagreement')

    def test_fft_can_lose(self):
        fixture = [dict(r,prove_ms='100' if r['mode']=='dense' else '120') for r in self.rows]
        shapes,summary = evaluate(fixture,study='disagreement')
        self.assertEqual(summary[2][1],6)
        self.assertEqual(summary[3][1],0)
        self.assertAlmostEqual(summary[3][2],.2)
        self.assertEqual(summary[3][-1],0)
        self.assertTrue(all(s[-1]==0 for s in shapes))

    def test_order_and_omissions(self):
        from holdout import DIAGNOSTICS, diagnostics
        for a,b in zip(diagnostics(self.rows),records(BASE/'disagreement_diagnostics.csv'),strict=True):
            self.assertEqual(list(b),DIAGNOSTICS)
            self.assertEqual(list(map(str,a)),list(b.values()))
        # Give the first arm a consistent advantage, independent of its name.
        fixture = [dict(r,prove_ms=str(100+i%2)) for i,r in enumerate(self.rows)]
        for row in diagnostics(fixture):
            self.assertEqual(row[8:11],(3,0,0))
            self.assertEqual(row[11],0)
            self.assertLess(row[12],0)
            self.assertGreater(row[13],0)
