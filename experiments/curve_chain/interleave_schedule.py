"""Prespecified balanced randomization for four paths and three draws."""
from random import Random

ARMS = ('full','hybrid','shared')


def schedule():
    rng = Random(21015)
    paths = list(range(4))
    rng.shuffle(paths)
    base = list(ARMS)
    rng.shuffle(base)
    blocks = []
    for j,i in enumerate(paths):
        order = base if j%2 else base[::-1]
        rotations = [order[k:]+order[:k] for k in range(3)]
        rng.shuffle(rotations)
        blocks.extend((i,r,*rotations[r]) for r in range(3))
    rng.shuffle(blocks)
    return ''.join(' '.join(map(str,b))+'\n' for b in blocks)


if __name__=='__main__':
    print(schedule(),end='')
