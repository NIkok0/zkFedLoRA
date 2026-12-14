import copy
import csv
import unittest

from analyze import ROOT, validate
from policy import CALIBRATION, HOLDOUT, shapes, fit, select


class BackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT/'trials.csv').open() as f:
            cls.rows = list(csv.DictReader(f))
        cls.grid = {**CALIBRATION,**HOLDOUT}
        cls.data = validate(cls.rows,cls.grid)

    def test_no_leakage(self):
        self.assertFalse(set(shapes(CALIBRATION)) & set(shapes(HOLDOUT)))
        coeff = fit(self.data)
        self.assertEqual(coeff,fit({k:self.data[k] for k in shapes(CALIBRATION)}))
        for shape in shapes(HOLDOUT):
            pair = self.data[shape][0]
            clean = [{k:x[k] for k in ('domain','constraints','a','b','k','g2')} for x in pair]
            v1 = pair[0]['v1']
            self.assertEqual(select(coeff,*pair,v1), select(coeff,*clean,v1))
            self.assertEqual(select([0]*5,*pair,v1)[0],v1)

    def test_corruption(self):
        for field in ('domain','sse','a','seed','position','mode','bytes'):
            rows = copy.deepcopy(self.rows)
            rows[0][field]='-1'
            with self.assertRaises(ValueError):
                validate(rows,self.grid)
        for bad in [self.rows[:-1],self.rows+self.rows[:1]]:
            with self.assertRaises(ValueError):
                validate(bad,self.grid)
