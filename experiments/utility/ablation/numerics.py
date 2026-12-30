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


def integer_scores(e, n, t, x):
    """Squared-error numerators K_p, K_a and their common denominator D L."""
    e = np.asarray(e, dtype=object)
    x = np.asarray(x, dtype=object)
    n, t = int(n), int(t)
    p = int(np.sum(e * e))
    projected = x @ e
    q = int(np.sum(projected * projected))
    d = e.shape[0]
    trace = d * t + int(np.sum(x * x))
    if n <= 0 or t < 0 or trace <= 0:
        raise ValueError("invalid client count or metric")
    return p * trace, d * (p * t + q), (n * 2**32)**2 * trace


def _report(kp, ka, denominator):
    # Keep the historical output schema. Only integer comparisons decide acceptance.
    return dict(p=(kp / denominator)**.5, a=(ka / denominator)**.5,
                pass_p=kp * 250000 <= denominator, pass_a=ka * 250000 <= denominator)


def errors(e, n, t, x):
    return _report(*integer_scores(e, n, t, x))


def _select(options, ranking):
    """Choose within one fixed projection and metric. Exact ties retain the first item."""
    def key(item, arm):
        _, report, kp, ka = item
        p, a = (kp, ka) if ranking == "integer" else (report["p"], report["a"])
        return p if arm == "param" else a if arm == "act" else max(p, a)

    return {arm: min(options, key=lambda item: key(item, arm))[:2] for arm in ARMS[:3]}


def candidates(target, total, n, metric, r, *, ranking="legacy"):
    """Keep archived replay order by default. Opt in to exact post-rounding ranking."""
    if ranking not in ("legacy", "integer"):
        raise ValueError("ranking must be 'legacy' or 'integer'")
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
        kp, ka, den = integer_scores(n * integer(a) - total, n, t, x)
        z = _report(kp, ka, den)
        options[digest] = (a, dict(**z, rank=r, hash=digest), kp, ka)
    return _select(options.values(), ranking)


def passes(z):return z['pass_p'] and z['pass_a']
