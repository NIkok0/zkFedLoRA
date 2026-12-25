"""Resume a width/rank/client sweep serially, prioritizing crossover measurements."""
import sys,os
from pathlib import Path
from run import GRID,MODES,load,paired,run
from report import evidence,report

def sweep(dst,limit):
    os.environ.update(GOMAXPROCS='4',GOMEMLIMIT='6000MiB')
    run(dst,'scan',GRID)
    report()
    for n in (10,11):
        paired(dst,(64,8,n))
        report()
    seen={(x['width'],x['rank'],x['clients']) for x in evidence()}
    def cost(s):
        a,b=[load(s,m)['constraints'] for m in MODES]
        return a+b,abs(a-b)/max(a,b)
    priority = {(128, 8, 8): 0, (128, 8, 16): 1}

    def scheduling_key(shape):
        total, gap = cost(shape)
        if total > limit:
            return priority.get(shape, 2), 1, total, gap
        return priority.get(shape, 2), 0, gap, total

    for s in sorted(set(GRID) - seen, key=scheduling_key):
        if cost(s)[0]<=limit:
            paired(dst,s)
        else:
            run(dst,'prove',[s])
        report()

if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    sweep(Path(sys.argv[1]).resolve(),int(sys.argv[2]) if len(sys.argv)>2 else 3200000)
