import unittest
from score import *
from unittest.mock import patch
import score

class TailTests(unittest.TestCase):
    def test_frozen_routes_and_schedule(self):
        ps=freeze()
        assert len(ps)==54
        for p in ps:
            first=next(q for q in ps if q['w']==p['w'] and q['n']==p['n'] and q['h']==p['h'] and q['load']==p['load'].split('-')[0])
            assert all(first[s]==p[s] for s in POLICIES)
        for w,n in GROUPS:
            for i in range(3):
                configure(i)
                caps,blocks=worker.schedule(w,n)
                for j in (0,2,4):
                    assert sorted(blocks[j])==CELLS and blocks[j]==blocks[j+1][::-1]

    def test_costs_and_resampling(self):
        ps=freeze()
        cold=np.array([[2,4,8]])
        hot=np.array([[1,2,3,4,5,6]])
        a=costs(cold,hot,[{'counts':[6,3,1]}])
        assert a.tolist()==[[[8+24+15+6,10+6+15+6,12+12+9+6]]]
        with patch.object(score,'obtain',lambda w,n,i:(cold[0],np.tile(hot,(3,2,1)))):
            t,x=simulate(64,10,ps[:18],np.random.default_rng(1),100)
            assert x.shape==(104,18,3) and np.all(x==x[0])
            for j,p in enumerate(ps[:18]):
                for i,s in enumerate(POLICIES):
                    assert np.isclose(x[0,j,i],100*(t[0,j,p[s]]/min(t[0,j])-1))

if __name__ == '__main__':
    unittest.main()
