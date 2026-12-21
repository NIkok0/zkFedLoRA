"""Shape-only dispatch for the joint low8 error relation, before timing."""
from itertools import product
from pathlib import Path
from statistics import median
import sys

import numpy as np
from activation_stats import records
from analyze import save

GRID = tuple(product((64,128,256,512),(4,5,6,8,16),(2,4,8,16)))
MEASURED = ((64,4,2),(64,8,8),(128,4,2),(64,4,16),(64,6,16))


def counts(w,r,n):
    if w not in (64,128,256,512) or r not in (4,5,6,8,16) or not 2<=n<=16:
        raise ValueError('unsupported grid shape')
    k = r*(n+1)
    triangle = k*(k+1)//2
    dense = w*w*(k+9)+8*w
    shared = 8*w*k+(2*w+10)*triangle
    return dense,shared,shared+w*triangle


def dispatch(w,r,n):
    d,g,_ = counts(w,r,n)
    return 'dense' if d<=g else 'shared'


def energy(w,r,n):
    # Small integers, even at width 512: |R|<=2048, |XR|<=2^21.
    rng = np.random.default_rng(335000+w*1000+r*20+n)
    def draw(a,b):
        return rng.integers(-2,3,(a,b),dtype=np.int64)
    u,v,x = draw(w,r*(n+1)),draw(r*(n+1),w),draw(8,w)
    u[:,-r:] *= -n
    e = u@v
    p = np.sum(e*e)
    q = np.sum((x@e)**2)
    z,right = x@u,v@v.T
    if p!=np.sum((u.T@u)*right) or q!=np.sum((z.T@z)*right):
        raise ValueError('arithmetic mismatch')
    return int(p),int(3*p+q)


def grid():
    for shape in GRID:
        yield (*shape,*counts(*shape),dispatch(*shape),*energy(*shape))


def summary(rows):
    panels = {}
    for row in rows:
        shape = tuple(int(row[f]) for f in ('width','rank','clients'))
        mode = row['mode']
        trial = int(row['trial'])
        panel = panels.setdefault(shape,{}).setdefault(mode,{})
        c = int(row['constraints'])
        if (trial in panel or not 0<=trial<=4 or c<=0 or int(row['domain'])!=1<<(c-1).bit_length()
            or int(row['proof_bytes'])!=196 or not all(0<float(row[f])<np.inf for f in ('prove_ms','verify_ms'))):
            raise ValueError('invalid timing row')
        panel[trial] = row
    if set(panels)!=set(MEASURED):
        raise ValueError('incomplete shape panel')
    for shape in MEASURED:
        modes = panels[shape]
        if set(modes)!=({'dense','shared','bits','separate'} if shape==MEASURED[0] else {'dense','shared'}):
            raise ValueError('missing arm')
        for mode,panel in modes.items():
            if len(panel)!=5 or len({x['constraints'] for x in panel.values()})!=1:
                raise ValueError('incomplete repeats')
            times = [float(panel[t]['prove_ms']) for t in range(1,5)]
            yield (*shape,mode,int(panel[0]['constraints']),int(panel[0]['domain']),median(times),
                   median(float(panel[t]['verify_ms']) for t in range(1,5)),sum(times),dispatch(*shape))


def replay(values):
    # Secondary rule motivated by the first two measurements. Do not fit times.
    for shape in MEASURED:
        arms = {row[3]:row for row in values if row[:3]==shape}
        raw = dispatch(*shape)
        domain = 'dense' if arms['dense'][5]<arms['shared'][5] else 'shared'
        oracle = min(('dense','shared'),key=lambda m:arms[m][6])
        yield (*shape,raw,domain,oracle,*(arms[m][8] for m in ('dense','shared',raw,domain)),
               min(arms[m][8] for m in ('dense','shared')))


if __name__=='__main__':
    path = Path(sys.argv[1])
    save(path,'joint_grid.csv','width rank clients dense_mult shared_mult separate_mult choice parameter_sq activation_energy'.split(),grid())
    if '--grid' not in sys.argv:
        raw = [row for shape in MEASURED for row in records(path/('scale_%d_%d_%d.csv'%shape))]
        values = list(summary(raw))
        save(path,'joint_scale.csv',list(raw[0]),[list(r.values()) for r in raw])
        save(path,'joint_scale_summary.csv','width rank clients mode constraints domain median_prove_ms median_verify_ms total_prove_ms choice'.split(),values)
        save(path,'joint_dispatch.csv','width rank clients arithmetic fft faster_median dense_ms shared_ms arithmetic_ms fft_ms best_total_ms'.split(),replay(values))
