import csv
import unittest

import analyze as a


class ExperimentChecks(unittest.TestCase):
    def test_policy_boundaries(self):
        zero=[0]*5
        for p in a.POLICIES:
            self.assertTrue(a.decision(zero,p)[0])
            self.assertFalse(a.decision([a.TAU+1]+zero[1:],p)[0])
        step=a.R//64
        self.assertTrue(a.decision([(64*step)**2]+zero[1:],'64')[0])
        self.assertFalse(a.decision([(64*step)**2+1]+zero[1:],'64')[0])
        self.assertEqual(a.radii([0,1,2,4,5]),[0,1,2,2,3])

    def test_replay(self):
        for path in (a.HERE,a.HERE/'confirmation'):
            with (path/'layers.csv').open() as f:
                rows=list(csv.DictReader(f))
            rounds,stats,quality=a.analyze(rows)
            self.assertEqual((len(rounds),len(stats),len(quality)),(120,23,5))
            for file,results in [('rounds',rounds),('quality',quality),('budgets',stats)]:
                with (path/(file+'.csv')).open() as f:
                    saved=list(csv.DictReader(f))
                self.assertEqual(len(saved),len(results))
                for row,expected in zip(saved,results):
                    self.assertEqual({k:str(v) for k,v in expected.items()},
                                     {k:v for k,v in row.items() if v!=''} |
                                     {k:'' for k,v in expected.items() if v==''})
            for key in ('before','after','sources','input_hash'):
                with self.assertRaises(ValueError):
                    a.analyze([{**rows[0],key:'0'}]+rows[1:])
            with self.assertRaises(ValueError):
                a.analyze(rows[:-1])

    def test_first_rejection(self):
        rows=a.read('layers.csv')
        case=next(x for x in rows if x['mode']=='mid5' and x['round']=='1')
        case['node_sse']='|'.join(map(str,[a.TAU]*5))
        _,stats,_=a.analyze(rows)
        policy=next(x for x in stats if x['mode']=='mid5' and x['policy']=='64')
        self.assertEqual(policy['prefixes'].split('|')[0],'0')
        self.assertLess(policy['active_trials'],48)

    def test_disjoint(self):
        with (a.HERE.parent/'results/tinystories_alignment_long_horizon/data_windows.csv').open() as f:
            src=list(csv.DictReader(f))
        dst=a.read('confirmation/data_windows.csv')
        self.assertEqual(len(dst),896)
        for field in ('dataset_row','window_sha256'):
            self.assertEqual(len({r[field] for r in src+dst}),1792)
        for field in ('split','seed','client','slot'):
            self.assertEqual([r[field] for r in src],[r[field] for r in dst])
