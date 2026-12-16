import unittest

from mixed_summary import choose


class SelectorTests(unittest.TestCase):
    def setUp(self):
        self.data = {
            '1111111': dict(samples_s=[10,10,10], setup_s=1, peak_KiB=2**20, wire_B=4732),
            '7': dict(samples_s=[8,12,14], setup_s=8, peak_KiB=2**21, wire_B=676),
        }

    def test_budget(self):
        self.assertIsNone(choose(self.data, .5))
        self.assertEqual(choose(self.data, 2, margin=.1)['plan'], '1111111')
        self.assertEqual(choose(self.data, 2)['plan'], '7')

    def test_calibration(self):
        result = choose(self.data, 2)
        self.assertEqual(result['best_heldout'], '1111111')
        self.assertAlmostEqual(result['regret_pct'], 30)
        self.assertEqual(choose(self.data, 2, cold=True)['plan'], '1111111')

    def test_tie_break(self):
        self.data['7']['samples_s'][0] = 10
        self.assertEqual(choose(self.data, 2)['plan'], '7')


if __name__=='__main__':
    unittest.main()
