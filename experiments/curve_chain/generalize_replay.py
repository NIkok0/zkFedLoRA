"""Five initializations, fixed data draws and dynamic ranks."""
from pathlib import Path
import sys

POLICY='222224444444'
SEEDS=range(27602,27607)
CASES=tuple(f'{POLICY}_{s}' for s in SEEDS)

if __name__=='__main__':
    from hetero_replay import replay
    from bucket_replay import schedule
    root,work=map(Path,sys.argv[1:])
    for seed,name in zip(SEEDS,CASES):
        print('seed',seed,name,flush=True)
        replay(root,work,(name,),seed=seed,select=schedule,budget=None)
