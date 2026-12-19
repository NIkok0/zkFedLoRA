import csv
import unittest

import numpy as np

from constrained import BASE
from joint import normalized, SEEDS
from joint_proof import pad
from joint_stats import load, summary, pairs


class JointTest(unittest.TestCase):
    def test_energy_units(self):
        rng = np.random.default_rng(327)
        x = rng.normal(size=(17,8))
        e = rng.normal(size=(8,5))
        self.assertAlmostEqual(normalized(e,np.eye(8)),np.linalg.norm(e))
        self.assertAlmostEqual(normalized(e,x.T@x/17),np.sqrt(8)*np.linalg.norm(x@e)/np.linalg.norm(x))
        self.assertAlmostEqual(normalized(e,9*x.T@x),normalized(e,x.T@x))

    def test_padding_product(self):
        rng = np.random.default_rng(327)
        b,a = rng.integers(-50,50,(64,4)),rng.integers(-50,50,(4,64))
        p = pad(dict(a=a.flatten().tolist(),b=b.flatten().tolist()),8)
        np.testing.assert_array_equal(b@a, np.reshape(p['b'],(64,8))@np.reshape(p['a'],(8,64)))

    def test_clean_windows(self):
        def read(path):
            with path.open() as f:
                return list(csv.DictReader(f))
        new = read(BASE/'joint_windows.csv')
        old = read(BASE.parent/'tinystories_alignment_long_horizon/data_windows.csv')
        for name in ('fresh','loop','horizon'):
            old.extend(read(BASE/f'{name}_windows.csv'))
        for field in ('dataset_row','window_sha256'):
            self.assertEqual(len({r[field] for r in new}),3200)
            self.assertTrue({r[field] for r in new}.isdisjoint(r[field] for r in old))
        expected = [(0,'cal'),(0,'test')]+[(s,str(i)) for s in SEEDS for i in (7,9,11,13)]
        self.assertEqual([(int(r['seed']),r['client'],int(r['slot'])) for r in new],
                         [(s,c,i) for s,c in expected for i in range(64)])

    def test_summary(self):
        data = load(BASE)
        for file,rows,n in [('summary',summary(data),1),('pairs',pairs(data),3)]:
            with (BASE/f'joint_{file}.csv').open() as f:
                saved = list(csv.reader(f))[1:]
            for row, expected in zip(rows,saved,strict=True):
                self.assertEqual(list(row[:n]),expected[:n])
                np.testing.assert_allclose(row[n:],np.array(expected[n:],float),rtol=1e-9,atol=1e-14)

    def test_cost_projection(self):
        from joint_cost import costs, projected
        data = load(BASE)
        archive = list(csv.reader((BASE/'joint_projection.csv').read_text().splitlines()))[1:]
        for row, expected in zip(projected(data,costs(BASE)),archive,strict=True):
            self.assertEqual(row[0], expected[0])
            np.testing.assert_allclose(row[1:],np.array(expected[1:],float),rtol=1e-9)
            accepted = sum(r['accepted'] for (_,mode),run in data.items() if mode==row[0] for r in run)
            self.assertEqual(sum(row[1:5]),2*accepted)
