import unittest

from sketch_stats import BASE,records,audit,summarize


class SketchTests(unittest.TestCase):
    def setUp(self):
        self.rows = records(BASE/'sketch.csv')

    def test_summary(self):
        for row,expected in zip(summarize(self.rows),records(BASE/'sketch_summary.csv'),strict=True):
            for x,y in zip(row,expected.values(),strict=True):
                if isinstance(x,float):
                    self.assertAlmostEqual(x,float(y),places=8)
                else:
                    self.assertEqual(str(x),y)
        data = audit(self.rows)
        self.assertEqual({data[n,'v','private']['rank'] for n in range(1,33)},{'5','6'})
        self.assertEqual(len({data[n,'v','private']['commitment'] for n in range(1,33)}),1)
        self.assertEqual(len({data[n,'out','private']['commitment'] for n in range(1,33)}),32)

    def test_wrong_version(self):
        data = audit(self.rows)
        data[14,'v','private']['commitment'] = data[14,'out','private']['commitment']
        with self.assertRaises(ValueError):
            audit(self.rows)

    def test_stale_out(self):
        data = audit(self.rows)
        data[2,'out','private']['commitment'] = data[1,'out','private']['commitment']
        with self.assertRaises(ValueError):
            audit(self.rows)

    def test_cache_accounting(self):
        data = audit(self.rows)
        data[1,'v','cached']['metric_bytes']='32'
        with self.assertRaises(ValueError):
            audit(self.rows)
