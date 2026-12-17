"""Check ordering, capacity and coupling of the allocation controls."""
import unittest

from adaptive_replay import OPTIONS, choose
from ablation_replay import worst, permute


class TestAllocation(unittest.TestCase):
    def test_reverse(self):
        energy=[[8]*8,[6]*8,[4]*8,[2]*8]
        p=choose('spectral',energy)
        self.assertEqual(p,(8,5,4,2))
        self.assertEqual(worst(p,energy),(2,4,5,8))
        self.assertEqual(worst((5,5,5,4),energy),(4,5,5,5))

    def test_coupled(self):
        for p in OPTIONS:
            src=[''.join(map(str,p))]*4
            a=permute('shuffle',src,27602,2)
            b=permute('balanced_random',src,27602,2)
            for x,y in zip(a,b):
                self.assertEqual(sorted(x),sorted(src[0]))
                self.assertEqual(x.index(min(x)),y.index('4'))
