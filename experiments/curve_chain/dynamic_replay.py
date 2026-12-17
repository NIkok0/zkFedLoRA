"""Each schedule is a sequence of three rank allocations in slot order."""
import sys
from pathlib import Path

CASES = ('245824582458', '245845828245', '245845822458',
         '245845555554', '245824584555')

if __name__ == '__main__':
    from hetero_replay import replay
    replay(Path(sys.argv[1]), Path(sys.argv[2]), CASES)
