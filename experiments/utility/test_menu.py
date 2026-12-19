import csv
import unittest
from copy import deepcopy
from collections import Counter
import numpy as np
from menu_chain import select,MODES,PRIMARY,digest
from menu_stats import BASE,load,summary,validate


def records(name):
    with (BASE/f'menu_{name}.csv').open() as f:
        return list(csv.DictReader(f))


class MenuTests(unittest.TestCase):
    def test_capacity(self):
        for i in range(4,9):
            for j in range(4,9):
                self.assertEqual(select('fixed8',i,j),8)
                self.assertEqual(select('adaptive',i,j),{4:4,5:5,6:6,7:8,8:8}[max(i,j)])
        for args in [('adaptive',3,4),('fixed8',8,9),('other',4,4)]:
            with self.assertRaises(ValueError):
                select(*args)

    def test_coverage(self):
        rows = load(BASE)
        validate(rows)
        self.assertEqual(len(rows),132)
        capacities = Counter(int(r['capacity']) for r in rows
                             if r['mode']=='adaptive' and int(r['seed'])==PRIMARY)
        self.assertEqual(capacities,{5:58,6:6})
        for result,stored in zip(summary(rows),records('summary'),strict=True):
            self.assertEqual(result[0],stored['scope'])
            np.testing.assert_allclose(result[1:],np.array(list(stored.values())[1:],float),rtol=1e-10)

    def test_archive_rejection(self):
        rows = load(BASE)
        for index,key,value in [(0,'capacity','5'),(1,'round_state',rows[0]['round_state']),
                                (1,'vk_sha256',rows[0]['vk_sha256']),(1,'total_ms','nan'),
                                (4,'proof_sha256',rows[0]['proof_sha256'])]:
            changed = deepcopy(rows)
            changed[index][key] = value
            with self.assertRaises(ValueError):
                validate(changed)
        with self.assertRaises(ValueError):
            validate(rows[:-1])

    def test_online(self):
        rows = load(BASE)
        live = records('live')
        self.assertEqual([r['mode'] for r in live],list(MODES))
        for r in live:
            seq = [x for x in rows if x['mode']==r['mode'] and int(x['seed'])==PRIMARY]
            self.assertEqual(int(r['rounds']),32)
            self.assertEqual(r['head'],digest([seq[-1]['round_state'],seq[-1]['proof_sha256']]))
            seconds = sum(float(x['prove_ms']) for x in seq)/1000
            self.assertAlmostEqual(seconds,float(r['offline_prove_s']))
            self.assertAlmostEqual(seconds+float(r['training_with_gate_s']),float(r['serial_estimate_s']))
            self.assertTrue(0<float(r['gate_s'])<float(r['training_with_gate_s']))

    def test_negative(self):
        rows = records('negative')
        tests = {'candidate','receipt','replanned_state','other_capacity','prior_proof'}
        self.assertEqual(len(rows),15)
        self.assertEqual({(int(r['round']),r['test']) for r in rows},
                         {(n,t) for n in (2,14,19) for t in tests})
