import unittest
from unittest.mock import patch
import numpy as np

from relative import (ALL,BASE,NEW,PRED,metrics,predict,records,training)
from relative_check import evaluate,locked


class Relative(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table,cls.labels = training()
        extra,cls.pred = locked()
        cls.table.update(extra)

    def replay(self,file,values):
        for r,v in zip(records(BASE/f'relative_{file}.csv'),values,strict=True):
            for a,b in zip(r.values(),v,strict=True):
                if isinstance(b,float):
                    self.assertAlmostEqual(float(a),b,places=8)
                else:
                    self.assertEqual(a,str(b))

    def test_nested_folds(self):
        # Never provide the two held-out times, including during inner calibration.
        rows = []
        for s in ALL:
            masked = {k:v for k,v in self.labels.items() if k[0]!=s}
            rows.append(predict(self.table,masked,s))
        self.replay('cv',rows)
        self.replay('metrics',metrics(rows,self.labels))

    def test_decisions(self):
        self.assertEqual(len(set(ALL+NEW)),22)
        self.replay('predictions',[predict(self.table,self.labels,s) for s in NEW])
        for row in self.pred:
            r = dict(zip(PRED,row,strict=True))
            expected = bool(r['stable']) and abs(r['log_ratio'])>r['error_cutoff']
            self.assertEqual(bool(r['use_model']),expected)
            self.assertEqual(r['gated'],r['relative'] if expected else r['fft'])

    def test_disagreement(self):
        # Synthetic opposite sign exercises override, exact cutoff and unstable folds.
        direction = 1 if self.pred[0][8]=='dense' else -1
        def model(value):
            return np.r_[direction*value,np.zeros(6)]
        for score,inner,use in [(.2,.1,1),(.1,.1,0),(.3,-.1,0)]:
            with patch('relative.calibrate',return_value=(model(score),np.array([model(inner)]),.1)):
                row = predict(self.table,self.labels,NEW[0])
                self.assertNotEqual(row[8],row[-2])
                self.assertEqual(row[6],use)
                self.assertEqual(row[-1],row[-2] if use else row[8])

    def test_prospective(self):
        rows = records(BASE/'relative_raw.csv')
        keys = records(BASE/'relative_keys.csv')
        obs,scores = evaluate(rows,keys)
        self.replay('observed',obs)
        self.replay('prospective',scores)
        self.assertEqual((obs,scores),evaluate(
            [dict(r,prove_ms='1') if r['trial']=='0' else r for r in rows],keys))
        for bad in (rows[:-1],rows[::-1],[dict(rows[0],prove_ms='inf')]+rows[1:]):
            with self.assertRaises(ValueError):
                evaluate(bad,keys)
        with self.assertRaises(ValueError):
            evaluate(rows,keys[1:])
