import unittest

from choose import decide
from scale import seconds


class ScaleTests(unittest.TestCase):
    def test_go_time_units(self):
        for value, expected in [('1m2.5s', 62.5), ('2s', 2), ('4ms', .004),
                                ('3µs', .000003), ('100ns', .0000001)]:
            self.assertAlmostEqual(seconds(value), expected)
        with self.assertRaises(ValueError):
            seconds('1.2')

    def test_selection(self):
        row = dict(direct_B=1500, recursive_B=500, direct_vk_B=500,
                   recursive_vk_B=2000, prove_s=1, setup_s=3, paired_saved_ms=10)
        self.assertEqual(decide(row, 100)[0], 'direct')
        self.assertEqual(decide(row, 101)[0], 'recursive')
        self.assertEqual(decide(row, 101, setup=True)[0], 'direct')
        self.assertEqual(decide(row, 1, bandwidth=1000)[0], 'recursive')
        self.assertEqual(decide(row, 1, bandwidth=1000, cold_key=True)[0], 'direct')
        self.assertEqual(decide(dict(row, paired_saved_ms=-1), 10000)[0], 'direct')
        for rate in [0, -1, float('inf'), float('nan')]:
            with self.assertRaises(ValueError):
                decide(row, 1, bandwidth=rate)


if __name__ == '__main__':
    unittest.main()
