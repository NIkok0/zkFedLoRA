"""Pre-timing risk estimates using only P327 and public P328 circuit sizes."""
from experiment import GROUPS,R,RS,json,worker
from statistics import median,mean
from math import ceil
MENUS=[[4],[1,4],[2,4]]
MIX={'low':[6,3,1],'middle':[2,6,2],'high':[1,3,6]}
H=[10,60,240,960]
def weights(h,key):
    a=MIX[key.split('-')[0]]
    if '-' in key:
        b=MIX[key.split('-')[1]]
        return [h*(u+v)//20 for u,v in zip(a,b)]
    return [h*u//10 for u in a]

def features(w,n):
    s=json.loads((R/f'scan-{w}-{n}.json').read_text())
    C=[s[str(c)]['C'] for c in RS]
    D=[1<<(c-1).bit_length() for c in C]
    return C,D

def historical(w,n):
    C,D=features(w,n)
    for name in ('64-5','64-10','128-4','256-3'):
        d=json.loads((R.parent/'robust'/f'bench-{name}.json').read_text())
        old=sorted(d['sessions'][0]['cold'],key=lambda x:x['c'])
        cold=[(x['compile']+x['setup'])*C[i]/x['C'] for i,x in enumerate(old)]
        for b in range(3):
            rows=[x for block in d['blocks'][2*b:2*b+2] for x in block['rows']]
            online=[]
            for i,x in enumerate(old):
                # Match capacity levels by order, preserving correlated timing noise.
                base=median(t['prove']+t['verify'] for t in rows if t['c']==x['c'])
                online.append(base*(C[i]*D[i]/(x['C']*x['D']))**.4)
            yield cold,online

def estimate(cold,online,k):
    return [cold[2]+sum(k)*online[2],
            cold[2]+cold[0]+k[0]*online[0]+(k[1]+k[2])*online[2],
            cold[2]+cold[1]+(k[0]+k[1])*online[1]+k[2]*online[2]]

def choose(w,n,h,start):
    C,D=features(w,n)
    k=weights(h,start)
    proxy=[(c*d)**.4 for c,d in zip(C,D)]
    i=0 if start=='low' else 1
    hybrid=i+1 if sum(k[:i+1])*(proxy[2]-proxy[i])>14*proxy[i] else 0
    cases=[start]
    if h>=60 and start!='middle':
        cases.append(start+'-'+('high' if start=='low' else 'low'))
    losses=[]
    for cold,online in historical(w,n):
        for key in cases:
            costs=estimate(cold,online,weights(h,key))
            losses.append([100*(x/min(costs)-1) for x in costs])
    avg=[mean(x) for x in zip(*losses)]
    tail=[sorted(x)[ceil(.9*len(x))-1] for x in zip(*losses)]
    near=[i for i,v in enumerate(avg) if v<=min(avg)+3]
    robust=min(near,key=lambda i:(tail[i],avg[i],i))
    return dict(hybrid=hybrid,expected=avg.index(min(avg)),robust=robust,
                forecast_mean=avg,forecast_p90=tail)

def freeze():
    plans=[]
    for w,n in GROUPS:
        for h in H:
            for key in list(MIX)+(['low-high','high-low'] if h>=60 else []):
                k=weights(h,key)
                assert sum(k)==h
                plans.append(dict(w=w,n=n,h=h,load=key,counts=k,**choose(w,n,h,key.split('-')[0])))
    return plans
if __name__=='__main__':
    assert not (R/'lock.json').exists()
    worker.save(R/'lock.json',freeze())
