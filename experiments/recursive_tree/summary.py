"""Check paired observations. Times in bench.log are nanoseconds."""
from pathlib import Path
from statistics import median
import sys

def report(d):
    lines = (d/'bench.log').read_text().splitlines()
    if lines[-1] != 'PASS':
        raise ValueError('benchmark failed')
    rows = [tuple(map(int,line.split()[1:])) for line in lines if line.startswith('PAIR ')]
    if [r[0] for r in rows] != list(range(50)):
        raise ValueError('missing trial')
    old, new = [int(x) for x in next(x for x in lines if x.startswith('payload ')).split()[1:]]
    if old != 820 or new != (d/'outer.proof').stat().st_size:
        raise ValueError('unexpected proof size')
    print('payload',old,new,'reduction_pct',round(100*(1-new/old),3))
    for j,name in [(1,'native'),(2,'outer')]:
        values = sorted(row[j]/1e6 for row in rows)
        print(name,'median_ms',median(values),'p95_ms',values[47])
    print('median paired speedup',median(x/y for _,x,y in rows))
    print('faster pairs',sum(y<x for _,x,y in rows))

if __name__=='__main__':
    report(Path(sys.argv[1]))
