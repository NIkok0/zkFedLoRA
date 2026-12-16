"""Profile-guided contiguous window scheduling. No test timings enter forecast()."""
import itertools
from statistics import median

import numpy as np

from mixed_summary import R, STARTS
from tree import log, require


def nonnegative(x, y):
    """Exact small NNLS by enumerating the active columns."""
    candidates = []
    for n in range(1, x.shape[1]+1):
        for cols in itertools.combinations(range(x.shape[1]), n):
            beta = np.zeros(x.shape[1])
            beta[list(cols)] = np.linalg.lstsq(x[:,cols], y, rcond=None)[0]
            if np.min(beta)>=0:
                candidates.append((np.linalg.norm(x@beta-y), beta))
    return min(candidates,key=lambda p:p[0])[1]


def forecast(cal, single=False, fft=True):
    measured = {}
    for n, offsets in STARTS.items():
        rows = log(cal/f'span{n}.log','Window2101')
        shape, = [list(map(int,r[1:])) for r in rows if r[0]=='shape']
        require(shape[0]==n and shape[2]==1<<(shape[1]+6).bit_length(), 'FFT')
        proofs = [r for r in rows if r[0]=='prove']
        expected = [f's{n}_o{i}_r{j}' for i in offsets for j in range(3)]
        require(sorted(r[1] for r in proofs)==sorted(expected),'calibration coverage')
        setup, = [int(r[1])/1e9 for r in rows if r[0]=='setup']
        samples = [int(r[2])/1e9 for r in proofs]
        measured[n] = dict(constraints=shape[1], fft=shape[2],
                           seconds=samples[0] if single else median(samples),
                           peak=max(int(r[3]) for r in proofs), setup=setup)
    known = list(measured)
    slope, intercept = np.polyfit(known,[measured[n]['constraints'] for n in known],1)
    def features(c):
        power = (int(c)+6).bit_length()
        return [1, c/1e6]+([power*(1<<power)/1e6] if fft else [])
    x = np.array([features(measured[n]['constraints']) for n in known])
    fits = {k:nonnegative(x,np.array([measured[n][k] for n in known]))
            for k in ('seconds','peak','setup')}
    for n in (5,6):
        c = round(slope*n+intercept)
        measured[n] = dict(constraints=c,fft=1<<(c+6).bit_length(),
                           **{k:float(features(c)@b) for k,b in fits.items()})
    return measured


def allowed(radii, off, size):
    return (0<=off and size>=1 and off+size<=len(radii) and
            sum(radii[off:off+size]) <= (R if size==1 else size*R//2))


def schedule(profile, radii, gib, cold=False, margin=0):
    """Keep the best prefix per used-key set. Ties prefer fewer packets."""
    if not radii or any(r<0 or r>R for r in radii) or sum(radii)>len(radii)*R//2:
        return None
    table = [{} for _ in range(len(radii)+1)]
    table[0][0] = (0,0,())
    for off,states in enumerate(table[:-1]):
        for n,m in profile.items():
            if m['peak']*(1+margin)>gib*2**20 or not allowed(radii,off,n):
                continue
            target = table[off+n]
            bit = (1<<n) if cold else 0
            for mask,(cost,count,plan) in states.items():
                extra = m['setup'] if cold and not mask&bit else 0
                nxt = mask|bit
                candidate = (round(cost+m['seconds']+extra,9),count+1,plan+(n,))
                if nxt not in target or candidate<target[nxt]:
                    target[nxt] = candidate
    return min(table[-1].values())[2] if table[-1] else None


def partitions(n):
    if not n:
        yield ()
    for first in range(1,n+1):
        for suffix in partitions(n-first):
            yield (first,)+suffix
