import csv
import unittest
from collections import defaultdict
import numpy as np
from constrained import BASE
from dual import DEN,BOUND,solve,verdict
from frontier import limit,SEEDS
from frontier_stats import read,tables
from joint_stats import load
from joint_proof import pad


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


class FrontierTests(unittest.TestCase):
    def test_combination_needed(self):
        t = np.rint(np.diag([.1]*3+[.003,.0019])*DEN)/DEN
        result,bounds = solve(t,np.diag([1]*3+[.4,1.6]))
        p,a,dual = bounds[4]
        self.assertLess(max(p,a),1)
        self.assertGreater(dual,1)
        self.assertEqual(verdict(result,bounds),'combined')
        self.assertEqual(result[0],5)
        self.assertEqual(verdict(None,{4:(.99,.98,1.)}),'unknown')

    def test_rank_bounds(self):
        history = load(BASE)
        rows = records(BASE/'rank_bounds.csv')
        keys = [(int(r['seed']),int(r['round']),r['layer']) for r in rows]
        self.assertEqual(keys,[(s,n,k) for s,g in sorted(history) if g=='joint'
                               for n in range(1,33) for k in ('out','v')])
        for (seed,n,k),r in zip(keys,rows):
            self.assertEqual(history[seed,'joint'][n-1][k+'_rank'],int(r['old_rank']))
            rank = int(r['found_rank'])
            self.assertIn(rank,range(4,9))
            self.assertEqual(int(r['minimal_in_menu']),1)
            self.assertLessEqual(int(r['sq']),BOUND)
            self.assertLessEqual(float(r['act']),.002)
            bounds = {4:tuple(float(r[f+'_lb_sq']) for f in ('parameter','activation','joint'))}
            self.assertEqual(verdict((rank,),bounds),r['rank4_status'])
            lbs = [bounds[4][2]]+[float(r[f'r{i}_lb_sq']) for i in range(5,rank+1)]
            self.assertTrue(all(v>1+1e-8 for v in lbs[:-1]))
            self.assertLessEqual(lbs[-1],1+1e-8)

    def test_split_and_windows(self):
        self.assertAlmostEqual(sum(limit('split',k)**2 for k in ('out_proj','v_proj')),8e-6,15)
        new = records(BASE/'frontier_windows.csv')
        old = records(BASE.parent/'tinystories_alignment_long_horizon/data_windows.csv')
        for name in ('fresh','loop','horizon','joint'):
            old.extend(records(BASE/f'{name}_windows.csv'))
        for k in ('dataset_row','window_sha256'):
            self.assertEqual(len({r[k] for r in new}),3200)
            self.assertTrue({r[k] for r in new}.isdisjoint(r[k] for r in old))
        expected = [(0,'cal'),(0,'test')]+[(s,str(i)) for s in SEEDS for i in (7,9,11,13)]
        self.assertEqual([(int(r['seed']),r['client'],int(r['slot'])) for r in new],
                         [(s,c,i) for s,c in expected for i in range(64)])

    def test_results(self):
        for file,fields,rows in tables(read(BASE)):
            with (BASE/f'frontier_{file}.csv').open() as f:
                reader = csv.reader(f)
                self.assertEqual(next(reader),fields)
                n = {'pairs':3,'summary':1,'ranks':2}[file]
                for actual,expected in zip(rows,reader,strict=True):
                    self.assertEqual(list(actual[:n]),expected[:n])
                    np.testing.assert_allclose(actual[n:],np.array(expected[n:],float),rtol=1e-9,atol=1e-14)

    def test_rank5_pairs(self):
        b = np.arange(320).reshape(64,5)-160
        padded = pad(dict(a=b.T.flatten().tolist(),b=b.flatten().tolist()),8)
        np.testing.assert_array_equal(b@b.T,np.reshape(padded['b'],(64,8))@np.reshape(padded['a'],(8,64)))
        data = read(BASE)
        pairs = defaultdict(list)
        pins = defaultdict(set)
        for row in records(BASE/'rank5.csv'):
            _,s,n,k,r,o = row['sample'].split('-')
            self.assertEqual((r,o),('5','5'))
            run = data[int(s),'aware']
            self.assertGreater(int(n),1)
            self.assertEqual([x[k.split('_')[0]+'_rank'] for x in run[int(n)-2:int(n)]],[5,5])
            cap = int(row['circuit_rank'])
            pairs[row['sample']].append(cap)
            pins[cap].add(row['vk_sha256'])
            self.assertEqual(int(row['proof_bytes']),164)
            self.assertGreater(float(row['prove_cli_ms']),0)
            self.assertGreater(float(row['verify_cli_ms']),0)
        self.assertEqual(len(pairs),6)
        self.assertTrue(all(sorted(p)==[5,8] for p in pairs.values()))
        self.assertEqual([len(pins[k]) for k in (5,8)],[1,1])
        self.assertNotEqual(pins[5],pins[8])
