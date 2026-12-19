"""Joint parameter and activation bounds. Numerical exclusions and Q16 witnesses."""
from pathlib import Path
import sys
import numpy as np
from analyze import save
from constrained import BASE,residual
from joint import SEEDS,LIMIT,normalized
from joint_stats import load
from loop_stats import BOUND

DEN = 4*65536**2
EPS = np.sqrt(BOUND)/DEN
RANKS = (4,5,6,7,8)


def projections(t,g,r):
    lo,hi = 0.,1.
    for i in range(17):
        w = float(i) if i<2 else (lo+hi)/2
        m = (1-w)*np.eye(len(t))+w*g
        _,s,vt = np.linalg.svd(np.linalg.cholesky(m).T@t,full_matrices=False)
        v = vt[:r].T
        e = t@v@v.T-t
        p,a = np.sum(e*e),np.sum(e*(g@e))
        yield s[r:]@s[r:]/EPS**2,max(p,a)/EPS**2,v
        if i>=2:
            if a>p:
                lo = w
            else:
                hi = w


def shrinkages(u,s,vt,t,g,mode):
    if mode!='none' and len(s)>4:
        e = (u*s)@vt-t
        p = EPS**2-np.sum(e*e)
        a = EPS**2-np.sum(e*(g@e))
        energy = np.sum(u[:,4:]*(g@u[:,4:]),axis=0)
        if min(p,a)>0:
            directions = [s[4:]]
            if mode=='aware':
                directions += [s[4:]/(1+b*energy) for b in (.25,1.,4.,64.)]
            for d in directions:
                if np.linalg.norm(d)==0:
                    continue
                factor = min(np.sqrt(p/(d@d)),np.sqrt(a/(energy@d**2)))
                for fraction in (.97,.8):
                    vals = s.copy()
                    vals[4:] = np.maximum(0.,s[4:]-fraction*factor*d)
                    yield vals
    yield s


def solve(t,c,limit=LIMIT,ranks=RANKS,mode='none'):
    g = c*(len(c)/np.trace(c))*(EPS/limit)**2
    bounds = {}
    for rank in ranks:
        opts = list(projections(t,g,rank))
        lb = max(x[0] for x in opts)
        bounds[rank] = opts[0][0],opts[1][0],lb
        if lb>1+1e-8:
            continue
        for _,_,v in sorted(opts,key=lambda x:x[1]):
            u,s,rot = np.linalg.svd(t@v,full_matrices=False)
            vt = rot@v.T
            best = None
            for values in shrinkages(u,s,vt,t,g,mode):
                scale = np.sqrt(values)
                b = np.floor((u*scale)*65536+.5)/65536
                a = np.floor((scale[:,None]*vt)*65536+.5)/65536
                e = b@a-t
                act = normalized(e,c)
                if act>limit or np.sum(e*e)>EPS**2*(1+1e-12):
                    continue
                sq = residual(e,DEN)
                if sq>BOUND:
                    continue
                cost = np.linalg.norm(values[4:]),max(sq/BOUND,(act/limit)**2)
                if best is None or cost<best[0]:
                    best = cost,(rank,b,a,sq,act)
            if best is not None:
                return best[1],bounds
    return None,bounds


def verdict(result,bounds):
    if result is not None and result[0]==4:
        return 'feasible'
    for label,value in zip(('parameter','activation','combined'),bounds[4]):
        if value>1+1e-8:
            return label
    return 'unknown'


def replay(folder):
    prior = load(BASE)
    for seed in SEEDS:
        snapshots = np.load(folder/f'{seed}.npy')
        if len(snapshots)!=64:
            raise ValueError(seed)
        for j,(t,c) in enumerate(snapshots):
            n,k = j//2+1,('out','v')[j%2]
            old = prior[seed,'joint'][n-1][k+'_rank']
            result,bounds = solve(t,c)
            rank,_,_,sq,act = result or (None,)*5
            yield (seed,n,k,old,verdict(result,bounds),*bounds[4],rank,sq,act,
                   *(bounds[r][2] if r in bounds else None for r in RANKS[1:]),
                   int(rank is not None and all(bounds[r][2]>1+1e-8 for r in range(4,rank))))


if __name__=='__main__':
    path = Path(sys.argv[1])
    save(path,'rank_bounds.csv',['seed','round','layer','old_rank','rank4_status',
         'parameter_lb_sq','activation_lb_sq','joint_lb_sq','found_rank','sq','act',
         *(f'r{r}_lb_sq' for r in RANKS[1:]),'minimal_in_menu'],replay(path))
