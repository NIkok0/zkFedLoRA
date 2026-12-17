"""Selector controls independent of training data and the proving toolchain."""
import unittest

from adaptive_replay import OPTIONS, choose


class AllocationTests(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(len(set(OPTIONS)),28)
        for p in OPTIONS:
            self.assertEqual(sum(p),19)
            self.assertIn(sorted(p),([2,4,5,8],[4,5,5,5]))

    def test_concentration(self):
        # Largest norm at slot 0 but all of its energy fits one lane.
        energy = [[100]+[0]*7, [10]*8, [5]*5+[0]*3, [3]*4+[0]*4]
        self.assertEqual(choose('gradient',energy),(8,5,4,2))
        self.assertEqual(choose('spectral',energy),(2,8,5,4))

    def test_ties(self):
        for mode in ('gradient','spectral'):
            self.assertEqual(choose(mode,[[0]*8]*4),(2,4,5,8))


if __name__=='__main__':
    unittest.main()
