import unittest
from schedule import fit, choose, traces
from evaluate import replay


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.rows = traces()
        self.profile = fit(self.rows)

    def test_no_fit(self):
        self.assertIsNone(choose(self.profile,2048,8)['selected'])

    def test_cost_model(self):
        for n,mode in [(8,'tree1'),(13,'tree2'),(14,'flat')]:
            self.assertEqual(choose(self.profile,8192,n)['selected'],mode)
        self.assertEqual(choose(self.profile,4096,8,warm=True)['selected'],'tree2')
        self.assertEqual(choose(self.profile,8192,8,warm=True)['selected'],'flat')

    def test_required_groups(self):
        decision = choose(self.profile,8192,100,groups=True)
        self.assertNotIn('flat',[r['mode'] for r in decision['feasible']])

    def test_exact_budget(self):
        self.profile['tree1']['reserve_kib'] = 2048*1024
        self.assertEqual(choose(self.profile,2048,1)['selected'],'tree1')
        self.profile['tree1']['reserve_kib'] += 1
        self.assertIsNone(choose(self.profile,2048,1)['selected'])

    def test_bad_requests(self):
        with self.assertRaises(ValueError):
            choose(self.profile,4096,8,shape=(16,64,4,5,4))
        with self.assertRaises(ValueError):
            choose(self.profile,4096,0)
        with self.assertRaises(ValueError):
            fit(self.rows,margin=-1)
        self.rows['tree1'][0]['wall_s']='nan'
        with self.assertRaises(ValueError):
            fit(self.rows)

    def test_no_holdout_leakage(self):
        predicted = [r['selected'] for r in replay(self.rows,10)]
        self.rows['flat'][4].update(wall_s='1000',peak_kib='99999999')
        self.assertEqual(len(predicted),200)
        self.assertEqual(predicted,[r['selected'] for r in replay(self.rows,10)])


if __name__ == '__main__':
    unittest.main()
