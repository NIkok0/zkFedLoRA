from run import R,groups,save,schedule,json
from math import log2

def menus(rs):
    return [[rs[-1]]]+[[c,rs[-1]] for c in rs[:-1]]

def route(m,r):
    return min(c for c in m if c>=r)

def freeze():
    plans=[]
    for i,((w,n),rs) in enumerate(groups.items()):
        scan=json.loads((R/f'scan-{w}-{n}.json').read_text())
        C={c:scan[str(c)]['C'] for c in rs}
        D={c:1<<(C[c]-1).bit_length() for c in rs}
        proxy={c:(C[c]*D[c])**.4 for c in rs}
        online={c:1.914806234765688e-05*C[c]+6.46303459705992e-08*D[c]*log2(D[c]) for c in rs}
        ms=menus(rs)
        for mix in ([6,3,1],[1,3,6]):
            for h in (10,60,240,960):
                counts=[k*h//10 for k in mix]
                def total(m,cost):
                    return sum(k*cost[route(m,r)] for k,r in zip(counts,rs))
                def best(fn):
                    return min(ms,key=lambda m:(fn(m),len(m),m))
                short=ms[1 if mix[0]>mix[2] else 2]
                savings=total(ms[0],proxy)-total(short,proxy)
                choices=dict(rank=ms[1],constraints=best(lambda m:total(m,C)),
                             fft=best(lambda m:total(m,D)),
                             lifecycle=best(lambda m:total(m,online)+sum(.0002730988687254547*C[c] for c in m)),
                             hybrid=short if savings>14*proxy[short[0]] else ms[0])
                plans.append(dict(w=w,n=n,split='repeat' if i<2 else 'test',h=h,
                     mix='low' if mix[0]>mix[2] else 'high',counts=counts,choices=choices))
    return plans

if __name__=='__main__':
    f=R/'lock.json'
    assert not f.exists()
    save(f,freeze())
