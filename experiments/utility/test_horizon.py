import csv
import unittest

import numpy as np

from constrained import BASE
from horizon import SEEDS, diagnostics
from horizon_stats import load, endpoints, comparisons, factors


class HorizonTest(unittest.TestCase):
    def test_disjoint_windows(self):
        def read(path):
            with path.open() as f:
                return list(csv.DictReader(f))
        rows = read(BASE/'horizon_windows.csv')
        previous = (read(BASE.parent/'tinystories_alignment_long_horizon/data_windows.csv')
                    + read(BASE/'fresh_windows.csv') + read(BASE/'loop_windows.csv'))
        self.assertTrue(set(SEEDS).isdisjoint(int(r['seed']) for r in previous if r.get('seed')))
        for field in ('dataset_row', 'window_sha256'):
            values = {r[field] for r in rows}
            self.assertEqual(len(values), 3200)
            self.assertTrue(values.isdisjoint(r[field] for r in previous))
        expected = [(0,'cal'), (0,'test')] + [(s,str(c)) for s in SEEDS for c in (7,9,11,13)]
        self.assertEqual([(int(r['seed']),r['client'],int(r['slot'])) for r in rows],
                         [(s,c,j) for s,c in expected for j in range(64)])

    def test_factor_diagnostics(self):
        b = np.diag([1.,2.,3.])
        np.testing.assert_allclose(diagnostics(b, b*2), [np.sqrt(14),2*np.sqrt(14),3,3])

    def test_replay_summary(self):
        data = load(BASE)
        for s in SEEDS:
            for fixed, adaptive in zip(data[s,'rebalance'], data[s,'adaptive']):
                if adaptive['out_lift'] or adaptive['v_lift']:
                    break
                self.assertEqual(fixed['end'], adaptive['end'])
        for file, rows, offset in [('summary',endpoints(data),2), ('pairs',comparisons(data),4),
                                   ('factors',factors(data),2)]:
            with (BASE/f'horizon_{file}.csv').open() as f:
                saved = list(csv.reader(f))[1:]
            for row, expected in zip(rows, saved, strict=True):
                self.assertEqual(list(map(str,row[:offset])),expected[:offset])
                np.testing.assert_allclose(row[offset:],np.array(expected[offset:],float),
                                           rtol=1e-9,atol=1e-14)
