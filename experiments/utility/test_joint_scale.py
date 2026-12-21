import unittest
from collections import Counter
from activation_stats import BASE,records
from joint_scale import counts,dispatch,grid,summary,replay


class JointScaleTests(unittest.TestCase):
    def test_grid(self):
        stored = records(BASE/'joint_grid.csv')
        self.assertEqual(Counter(r['choice'] for r in stored),{'dense':12,'shared':68})
        for actual,row in zip(grid(),stored,strict=True):
            self.assertEqual(list(map(str,actual)),list(row.values()))

    def test_shape(self):
        self.assertEqual(dispatch(64,8,8),'dense')
        self.assertEqual(dispatch(128,8,8),'shared')
        for bad in ((32,5,4),(64,5,64),(512,32,2)):
            with self.assertRaises(ValueError):
                counts(*bad)

    def test_panels(self):
        raw = records(BASE/'joint_scale.csv')
        rows = records(BASE/'joint_scale_summary.csv')
        for actual,row in zip(summary(raw),rows,strict=True):
            for x,y in zip(actual,row.values(),strict=True):
                if isinstance(x,float):
                    self.assertAlmostEqual(x,float(y),places=7)
                else:
                    self.assertEqual(str(x),y)
        results = replay(list(summary(raw)))
        for actual,row in zip(results,records(BASE/'joint_dispatch.csv'),strict=True):
            for x,y in zip(actual,row.values(),strict=True):
                if isinstance(x,float):
                    self.assertAlmostEqual(x,float(y),places=7)
                else:
                    self.assertEqual(str(x),y)
        with self.assertRaises(ValueError):
            list(summary(raw[:-1]))
        with self.assertRaises(ValueError):
            list(summary(raw+[raw[0]]))
