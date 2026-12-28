"""Q16 candidate selection and integer checks, independent of the training runtime."""
import hashlib
import json

import numpy as np

from zkfedlora.tinystories_federated_bench import adapter_from_json
from zkfedlora.aggregation_error_bench import quantized_factors

ARMS=('param','act','dual','adaptive')

def sha(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def sketch(a):
    g=a.T@a
    v,q=np.linalg.eigh(g*(64/np.trace(g)))
    tail=v[:-8].mean()
    x=(q[:,-8:]*np.sqrt(np.maximum(v[-8:]-tail,0))).T
    t=int(np.rint(tail*2**48))
    x=np.rint(x*2**24).astype(np.int64)
    assert 0<=t<2**49 and np.max(np.abs(x))<2**28
    return t,x

def factors(a):
    return [a.b.rows,a.a.rows]
def integer(a):
    b,v=factors(a)
    return np.asarray(b,dtype=object)@np.asarray(v,dtype=object)
def errors(e,n,t,x):
    p=int(np.sum(e*e))
    q=x.astype(object)@e
    q=int(np.sum(q*q))
    trace=64*t+int(np.sum(x.astype(object)**2))
    den=(n*2**32)**2
    z=64*(p*t+q)
    assert trace>0
    return dict(p=(p/den)**.5,a=(z/(den*trace))**.5,
                pass_p=p*250000<=den,pass_a=z*250000<=den*trace)
def candidates(target,total,n,metric,r):
    t,x=metric
    g=np.eye(64)*(t/2**48)+(x/2**24).T@(x/2**24)
    g*=64/np.trace(g)
    lo,hi=0.,1.
    options={}
    for i in range(17):
        w=float(i) if i<2 else (lo+hi)/2
        m=(1-w)*np.eye(64)+w*g
        v=np.linalg.svd(np.linalg.cholesky(m).T@target,full_matrices=False)[2][:r].T
        y=target@v@v.T
        e=y-target
        if i>=2:
            if np.sum(e*(g@e))>np.sum(e*e):lo=w
            else:hi=w
        u,s,vt=np.linalg.svd(y,full_matrices=False)
        scale=np.sqrt(s[:r])
        raw=quantized_factors(u[:,:r]*scale,scale[:,None]*vt[:r])
        digest=sha(raw)
        if digest in options:continue
        a=adapter_from_json(raw,rank=r)
        z=errors(n*integer(a)-total,n,t,x)
        options[digest]=(a,dict(**z,rank=r,hash=digest))
    def score(item,k):
        z=item[1]
        return (z['p'] if k=='param' else z['a'] if k=='act' else max(z['p'],z['a']))
    return {k:min(options.values(),key=lambda item:score(item,k)) for k in ARMS[:3]}
def passes(z):return z['pass_p'] and z['pass_a']
