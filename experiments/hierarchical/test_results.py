import math
import unittest
import report as r


class Evidence(unittest.TestCase):
    def test_shapes(self):
        self.assertEqual(len(list(r.summary())),9)
        self.assertEqual(len(list(r.costs())),39)
        r.pilot()
        self.assertEqual(len(list(r.budgets())),15)

    def test_reject_changes(self):
        row=r.read('cohorts.csv')[0]
        for field in ('bound_sse','threshold','exact_sse','local_sse','certified'):
            with self.assertRaises(ValueError):
                r.verify_row({**row,field:'-1'},8,2)

    def test_rounding(self):
        self.assertEqual(r.allocate([0,1,4,5,16],64,4),[0,2,2,4,4])

    def test_quality(self):
        rows=r.read('quality.csv')
        self.assertEqual(len(rows),56)
        expected={(str(i),str(n),m) for i in range(27500,27506)
                  for n in r.SIZES for m in ('mid4','mid5')}
        expected.update((str(i),'4','mid-input') for i in range(1,9))
        self.assertEqual({(x['id'],x['n'],x['mode']) for x in rows},expected)
        for x in rows:
            self.assertTrue(math.isclose(float(x['nll'])-float(x['flat_nll']),float(x['delta'])))
