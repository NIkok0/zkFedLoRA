import unittest

import numpy as np

from cost import (ALL,BASE,FUTURE,MODELS,MODES,TRAIN,fit,forecast,history,
                  infer,inputs,records,score,structure)
from cost_check import evaluate,frozen


class Cost(unittest.TestCase):
    def setUp(self):
        self.table,self.pred = frozen()
        self.labels = history(self.table)

    def replay(self,name,values):
        for r,v in zip(records(BASE/f'cost_{name}.csv'),values,strict=True):
            for a,b in zip(r.values(),v,strict=True):
                if isinstance(b,float):
                    self.assertAlmostEqual(float(a),b,places=5)
                else:
                    self.assertEqual(a,str(b))

    def test_folds(self):
        self.assertEqual(len(set(ALL)),19)
        self.assertFalse(set(TRAIN)&set(FUTURE))
        cv = list(forecast(self.table,self.labels,TRAIN))
        self.replay('cv',cv)
        self.replay('metrics',score(self.table,self.labels,TRAIN,cv))
        for s in TRAIN:
            # Both labels of the held-out shape can be removed entirely.
            masked = {k:v for k,v in self.labels.items() if k[0]!=s}
            self.assertEqual(list(forecast(self.table,masked,[s])),[r for r in cv if r[:3]==s])

    def test_export(self):
        self.replay('predictions',forecast(self.table,self.labels,FUTURE))
        row, = records(BASE/'cost_weights.csv')
        weights = np.array(list(map(float,row.values())))
        np.testing.assert_allclose(weights,fit(self.table,self.labels,TRAIN,'full'),atol=1e-8)
        for s in FUTURE:
            pred, = [r for r in self.pred if r[:3]==s and r[3]=='full']
            np.testing.assert_allclose(infer(self.table,s,weights),pred[4:6],atol=1e-5)

    def test_structure(self):
        a = records(BASE/'cost_features.csv')
        for corrupt in (a[1:],a[::-1],[dict(a[0],domain='12')]+a[1:]):
            with self.assertRaises(ValueError):
                structure(corrupt)
        v = self.table[TRAIN[0],MODES[0]]
        self.assertEqual(inputs(v),inputs(dict(v,prove_ms=1)))
        for name,cols in MODELS.items():
            coef = fit(self.table,self.labels,TRAIN,name)
            for i in set(range(6))-set(cols):
                self.assertEqual(coef[i+1],0)

    def test_prospective(self):
        rows = records(BASE/'cost_raw.csv')
        keys = records(BASE/'cost_keys.csv')
        obs,metrics = evaluate(rows,keys)
        self.replay('observed',obs)
        self.replay('prospective',metrics)
        self.assertEqual((obs,metrics),evaluate(
            [dict(r,prove_ms='1') if r['trial']=='0' else r for r in rows],keys))
        for bad in (rows[:-1],rows[1::-1]+rows[2:],[dict(rows[0],prove_ms='nan')]+rows[1:]):
            with self.assertRaises(ValueError):
                evaluate(bad,keys)
        with self.assertRaises(ValueError):
            evaluate(rows,[dict(keys[0],b='1')]+keys[1:])
