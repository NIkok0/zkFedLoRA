"""Six fixed totals and a single trajectory that visits every bucket."""
import sys
from pathlib import Path

CASES = ('2222','2444','4444','2458','4488','8888','222224588888')


def schedule(case,seed,number,state,batch,keys):
    j=4*(number-2)
    return [case if len(case)==4 else case[j:j+4]]*len(keys)


if __name__=='__main__':
    from hetero_replay import replay
    replay(Path(sys.argv[1]),Path(sys.argv[2]),CASES,select=schedule,budget=None)
