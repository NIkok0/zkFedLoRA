"""Replay arithmetic and audit complete paired timing panels."""
import csv
from pathlib import Path
from statistics import median
import sys
import numpy as np
from analyze import save
from constrained import BASE
from dual import DEN,BOUND
from frontier_stats import read
from menu_inputs import PRIMARY


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def validate(folder):
    fixed = records(folder/'activation_fixed.csv')
    history = read(BASE)[PRIMARY,'aware']
    keys = [(n,k) for n in range(1,33) for k in ('out','v')]
    samples = {5:set(),6:set()}
    for r,(n,k) in zip(fixed,keys,strict=True):
        old = history[n-1]
        cap = int(r['capacity'])
        p,energy,trace,margin = (int(r[f]) for f in ('parameter_sq','energy','trace','margin'))
        a,b,bound = (float(r[f]) for f in ('fp64','fixed','squared_bound'))
        if (int(r['round'])!=n or r['layer']!=k or cap!=old[k+'_proof_rank'] or
            p!=old[k+'_sq'] or not 0<=p<=BOUND or trace<=0 or energy<0 or
            margin!=trace*DEN**2-64*500**2*energy or margin<0 or
            not np.all(np.isfinite([a,b,bound])) or not 0<=bound<1e-9 or
            abs(old[k+'_act']-a)>1e-12 or abs(b-np.sqrt(64*energy/(trace*DEN**2)))>1e-15 or
            abs(a*a-b*b)>bound+1e-18 or max(a,b)>.002 or len(bytes.fromhex(r['metric_hash']))!=32):
            raise ValueError((n,k))
        if n in (2,12,14,19):
            samples[cap].add(f'{n}-{k}')
    return samples


def summary(folder):
    for rank,samples in validate(folder).items():
        rows = records(folder/f'activation_r{rank}.csv')
        rows += records(folder/f'activation_batch_r{rank}.csv')
        modes = ('parameter','shared','separate','dense','batch')
        if len(rows)!=len(samples)*len(modes):
            raise ValueError('missing pairs')
        for mode in modes:
            part = [r for r in rows if r['mode']==mode]
            if {r['sample'] for r in part}!=samples:
                raise ValueError(mode)
            for r in part:
                if (int(r['rank'])!=rank or int(r['public_fields'])!=(1 if mode=='parameter' else 514)
                    or int(r['proof_bytes'])!=(196 if mode=='batch' else 164) or not all(0<float(r[f])<np.inf
                    for f in ('setup_ms','prove_ms','verify_ms'))):
                    raise ValueError(r)
            if len({(r['constraints'],r['setup_ms']) for r in part})!=1:
                raise ValueError('circuit mismatch')
            yield (rank,mode,len(part),int(part[0]['constraints']),int(part[0]['public_fields']),
                   *(median(float(r[f]) for r in part) for f in ('setup_ms','prove_ms','verify_ms')),int(part[0]['proof_bytes']))


if __name__=='__main__':
    folder = Path(sys.argv[1])
    save(folder,'activation_summary.csv','rank mode samples constraints public_fields setup_ms prove_ms verify_ms proof_bytes'.split(),list(summary(folder)))
