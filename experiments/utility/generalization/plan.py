"""Freeze predictions without opening any held-out measurements."""
from run import groups, R, load
from statistics import median
import json
import numpy as np

def features(d):
    return np.array([d['constraints'],d['domain']*(d['domain'].bit_length()-1)],dtype=float)

def online(d,r=None):
    return median(t['prove']+t['verify'] for t in d['trials']
                  if t['trial']>=0 and (r is None or t['rank']==r))

def init(d):
    return d['compile']+d['setup']

def nnls(x,y):
    # Enumerate the unconstrained solution and both edges of the positive quadrant.
    a=np.asarray(x)
    beta=np.linalg.lstsq(a,y,rcond=None)[0]
    options=[np.eye(2)[j]*(a[:,j]@y)/(a[:,j]@a[:,j]) for j in range(2)]
    if min(beta)>=0:
        options.append(beta)
    return min(options,key=lambda b:np.linalg.norm(a@b-y)).tolist()

def fit():
    train=[load(w,n,c,'bench') for (w,n),rs in list(groups.items())[:2] for c in rs]
    return [nnls([features(d) for d in train],[f(d) for d in train]) for f in (init,online)]

def menus(rs):
    return [[rs[-1]]]+[[c,rs[-1]] for c in rs[:-1]]

def route(m,r):
    return min(c for c in m if c>=r)

def choose(rs,cost):
    return min(menus(rs),key=lambda m:(cost(m),len(m),m))

def predict():
    beta=fit()
    plans=[]
    for (w,n),rs in list(groups.items())[2:]:
        d={c:load(w,n,c,'scan') for c in rs}
        estimates={c:np.array(beta)@features(d[c]) for c in rs}
        for mix in ([6,3,1],[1,3,6]):
            for h in (10,60,240,960):
                counts=[v*h//10 for v in mix]
                def total(m,f):
                    return sum(k*f(route(m,r)) for r,k in zip(rs,counts))
                def predicted(m):
                    return sum(estimates[c][0] for c in m)+total(m,lambda c:estimates[c][1])
                choices={'rank':[rs[0],rs[-1]]}
                for field,label in [('constraints','constraints'),('domain','fft')]:
                    choices[label]=choose(rs,lambda m:total(m,lambda c:d[c][field]))
                choices['lifecycle']=choose(rs,predicted)
                plans.append(dict(width=w,clients=n,rounds=h,counts=counts,choices=choices,
                                  predicted_s=[float(predicted(m)) for m in menus(rs)]))
    return dict(beta=beta,plans=plans)

if __name__=='__main__':
    path=R/'predictions.json'
    with path.open('x') as f:
        json.dump(predict(),f,indent=None)
        f.write('\n')
