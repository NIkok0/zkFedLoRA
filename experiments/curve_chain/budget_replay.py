"""Three permutations and two non-permutation controls at total capacity 19."""
import sys
from pathlib import Path
from hetero_replay import replay

if __name__=='__main__':
    replay(Path(sys.argv[1]),Path(sys.argv[2]),('2458','4582','8245','4555','5554'))
