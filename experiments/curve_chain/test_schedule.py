import random
import unittest

from schedule import R, allowed, partitions, schedule


class SchedulingTests(unittest.TestCase):
    def test_all(self):
        rng = random.Random(2103)
        plans = list(partitions(7))
        self.assertEqual(len(set(plans)),64)
        for _ in range(100):
            profile = {n:dict(seconds=rng.randrange(1,30), setup=rng.randrange(1,100),
                              peak=n*2**20) for n in range(1,8)}
            radii = [rng.randrange(R*4//5) for _ in range(7)]
            gib = rng.randint(1,8)
            for cold in (True,False):
                def score(p):
                    cost = sum(profile[n]['seconds'] for n in p)
                    if cold:
                        cost += sum(profile[n]['setup'] for n in set(p))
                    return cost,len(p),p
                feasible = [p for p in plans if sum(radii)<=7*R//2 and max(p)<=gib
                            and all(allowed(radii,sum(p[:i]),n) for i,n in enumerate(p))]
                self.assertEqual(schedule(profile,radii,gib,cold), min(feasible,key=score,default=None))

    def test_budget(self):
        p = {n:dict(peak=2**20,seconds=1,setup=0) for n in (1,2)}
        self.assertEqual(schedule(p,[R,R,0,0],1),(1,1,2))
        self.assertIsNone(schedule(p,[R,R,0,1],1))
        self.assertIsNone(schedule(p,[0,0],1,margin=.1))
        self.assertIsNone(schedule(p,[-1,0],1))


if __name__=='__main__':
    unittest.main()
