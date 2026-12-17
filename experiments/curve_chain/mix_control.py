"""Additional training-only control for a randomly permuted 2458 mix."""
import sys
import time
from pathlib import Path

from ablation_replay import REPS, permute

CONTROLS=tuple(f'mixed{j}' for j in range(REPS))


def allocate(mode,seed,number,state,batch,keys):
    start=time.perf_counter()
    # Share the slot permutation with shuffle and balanced_random.
    ranks=permute('shuffle'+mode[-1],['2458']*4,seed,number)
    print('selection_s',mode,number,time.perf_counter()-start,flush=True)
    return ranks


if __name__=='__main__':
    from hetero_replay import replay
    replay(Path(sys.argv[1]),Path(sys.argv[2]),CONTROLS,seed=int(sys.argv[3]),select=allocate)
