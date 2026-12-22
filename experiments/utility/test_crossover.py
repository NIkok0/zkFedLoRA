from copy import deepcopy
from hashlib import sha256
import json
import unittest

from cost import BASE,records
from crossover import PLAN,N,schedule
from cross_stats import OUTCOMES,CONTROLS,balanced,load,replay,paired,statistics


class Crossover(unittest.TestCase):
    def test_schedule(self):
        entries = schedule()
        balanced(entries)
        self.assertEqual(len({e['seed'] for e in entries}),N)
        self.assertEqual(sum(len(e['failed']) for e in entries),3)
        entries[0]['order'] = entries[1]['order']
        with self.assertRaises(ValueError):
            balanced(entries)

    def test_windows(self):
        f = BASE/'cross_windows.csv'
        self.assertEqual(sha256(f.read_bytes()).hexdigest(),json.loads(PLAN.read_text())['windows_sha256'])
        rows = records(f)
        self.assertEqual(len(rows),832)
        for k in ('dataset_row','window_sha256'):
            self.assertEqual(len({r[k] for r in rows}),len(rows))
            self.assertFalse({r[k] for r in rows}&{r[k] for r in records(BASE/'live_windows.csv')})

    def test_paired_inference(self):
        # Eight wins give p=2/256, Holm p=4*2/256. Neutral control stays unadjusted.
        rows = [(i,k,m,10,10 if m=='gated' else 8) for i in range(N)
                for k in OUTCOMES for m in CONTROLS]
        for r in statistics(rows):
            if r[1]=='gated':
                self.assertEqual((r[3],r[7],r[8],r[9]),(8,1.,'',''))
            else:
                self.assertAlmostEqual(r[4],.2)
                self.assertEqual(r[7:],[2/256,8/256,1])
        with self.assertRaises(ValueError):
            statistics(rows[:-1])

    def test_archived_results(self):
        data = load(BASE)
        runs = replay(data)
        pairs = list(paired(runs))
        for name,values in [('summary',runs),('pairs',pairs),('metrics',statistics(pairs))]:
            for r,v in zip(records(BASE/f'cross_{name}.csv'),values,strict=True):
                for a,b in zip(r.values(),v,strict=True):
                    if isinstance(b,float):
                        self.assertAlmostEqual(float(a),b,places=9)
                    else:
                        self.assertEqual(a,str(b))
        for group,field in [(0,'inputs'),(1,'state'),(1,'proof'),(2,'period'),(2,'seed')]:
            copy = deepcopy(data)
            copy[group][0][field] = '0'
            with self.assertRaises(ValueError):
                replay(copy)
