import unittest
from copy import deepcopy

from model import TEST, decide, fit, history, monotone, shapes, validate


class SelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train=history()
        cls.weights={'no_fft':fit(cls.train,False),'fft_backend':fit(cls.train)}

    def test_boundary(self):
        self.assertGreater(monotone(262145)-monotone(262144),1000000)
        self.assertEqual(monotone(262144)-monotone(262143),1)
        with self.assertRaises(ValueError):
            monotone(1,alpha=0)

    def test_training_and_prediction(self):
        self.assertFalse(set(self.train).intersection(shapes(TEST)))
        self.assertEqual(len(shapes(TEST)),20)
        self.assertEqual(self.weights['no_fft'][1],0)
        for pairs in self.train.values():
            d,g=pairs[0]
            limited=[{k:v[k] for k in ('constraints','domain','a','b','k','g2')} for v in (d,g)]
            self.assertEqual(decide(d,g,self.weights),decide(*limited,self.weights))
            p,_=decide(d,g,self.weights)
            self.assertEqual(p['monotone_fft'],p['min_constraints'])
            tie,_=decide(d,d,self.weights)
            self.assertEqual(tie['fft_backend'],0)
            self.assertEqual(tie['min_constraints'],0)

    def test_corruption(self):
        shape=next(iter(self.train))
        rows=[x for pair in self.train[shape] for x in pair]
        grid={shape[:2]:(shape[2],)}
        validate(rows,grid)
        for key in ('seed','sse','domain','position','constraints','g2','bytes'):
            broken=deepcopy(rows)
            broken[-1][key]+=1
            with self.assertRaises(ValueError):
                validate(broken,grid)
        with self.assertRaises(ValueError):
            validate(rows[:-1],grid)


if __name__=='__main__':
    unittest.main()
