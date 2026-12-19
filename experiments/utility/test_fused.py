import unittest
from fused_stats import BASE,records,audit,tables,union


class FusedTests(unittest.TestCase):
    def setUp(self):
        self.rows = records(BASE/'fused.csv')

    def test_overlap(self):
        self.assertEqual(union([(8,12),(3,7),(3,5),(6,9),(14,16)]),11)

    def test_summary(self):
        for row,expected in zip(tables(self.rows),records(BASE/'fused_summary.csv'),strict=True):
            for x,y in zip(row,expected.values(),strict=True):
                if isinstance(x,float):
                    self.assertAlmostEqual(x,float(y),places=8)
                else:
                    self.assertEqual(str(x),y)

    def test_mismatched_pairs(self):
        for field,value in [('domain','0'),('rank','7'),('msm_union_ms','0'),('prove_ms','nan')]:
            with self.assertRaises(ValueError):
                audit([dict(self.rows[0],**{field:value})]+self.rows[1:])
        with self.assertRaises(ValueError):
            audit(self.rows[:-1])

    def test_commitment_reuse(self):
        r = next(r for r in self.rows if r['mode']=='private_joint' and r['rank']=='6')
        r['commitment'] = '00'*32
        with self.assertRaises(ValueError):
            audit(self.rows)
