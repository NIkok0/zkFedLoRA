"""Four allocation trajectories covering the 8, 14 and 16 total-rank family."""
import sys
from pathlib import Path
from bucket_replay import schedule

CASES=('2222','2444','4444','222224444444')

if __name__=='__main__':
    from hetero_replay import replay
    replay(Path(sys.argv[1]),Path(sys.argv[2]),CASES,select=schedule,budget=None)
