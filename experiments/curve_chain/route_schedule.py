"""Balanced four-treatment crossover with randomized labels and block order."""
from random import Random

ARMS=('full','hybrid','spread','shared')


def schedule():
    rng=Random(21018)
    arms=list(ARMS)
    rng.shuffle(arms)
    paths=list(range(4))
    rng.shuffle(paths)
    lines=[]
    for rep in range(3):
        for i,path in enumerate(paths):
            order=[arms[(j+i+rep)%4] for j in (0,1,3,2)]
            lines.append(f"{path} {rep} {' '.join(order)}\n")
    rng.shuffle(lines)
    return ''.join(lines)


if __name__=='__main__':
    print(schedule(),end='')
