"""Choose at most three circuit shapes using P3.2.24 only."""
from pathlib import Path
from statistics import median
from amortize import audit, shape, runtime
from paired import CAP, read, SEEDS
from report import save

BASE=Path(__file__).resolve().parents[2]/'results/utility/reuse'
HORIZON=20


def capacity(r,extra,small):
    high=CAP[r['policy']]
    need=max(r['ri'],r['ro'])
    if not 8<=need<=high or not 8<=small<=high:
        raise ValueError('unsupported rank')
    return small if r['clients']==extra and need<=small else high


def fit():
    rows=audit(BASE)
    data={}
    for s in sorted(set(map(shape,rows))):
        g=[r for r in rows if shape(r)==s]
        data[s]=(g[0]['compile']+g[0]['setup'],median(map(runtime,g)))
    plans=[]
    for p,high in CAP.items():
        inputs=[r for r in rows if r['policy']==p and r['arm']=='dynamic']
        for extra,small in [(0,high)]+[(n,k) for n in (4,11) for k in range(8,high)]:
            sizes=[capacity(r,extra,small) for r in inputs]
            shapes=[(r['clients'],s,s) for r,s in zip(inputs,sizes)]
            startup=sum(data[s][0] for s in sorted(set(shapes)))
            warm=sum(data[s][1] for s in shapes)
            plans.append(dict(policy=p,extra=extra,small=small,high=high,routed=sum(s<high for s in sizes),
                              startup_s=startup,warm_s=warm,score_s=startup+HORIZON*warm))
    return plans


if __name__=='__main__':
    plans=fit()
    save(Path(__file__).with_name('frozen.csv'),plans)
    for p in CAP:
        print(min((r for r in plans if r['policy']==p),key=lambda r:r['score_s']))
