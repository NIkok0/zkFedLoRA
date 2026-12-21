"""Recompute dispatch, trajectory continuity, versioning and paired costs."""
import math
from pathlib import Path
import sys

from activation_stats import BASE,records
from analyze import save
from frontier_stats import read
from online import TRIALS,POLICIES,choose,profiles,LAYERS,digest


def validate(rows,runs):
    costs,history = profiles(),read(BASE)
    groups = {(s,p):[] for s in TRIALS for p in POLICIES}
    totals = {(int(r['seed']),r['policy']):r for r in runs}
    if len(runs)!=len(groups) or totals.keys()!=groups.keys():
        raise ValueError('missing runs')
    for r in rows:
        groups[int(r['seed']),r['policy']].append(r)
    pins,versions,proofs = {},{},set()
    for (seed,policy),batch in groups.items():
        head = 'genesis'
        prior = dict.fromkeys(LAYERS,4)
        trajectory = history[seed,'aware']
        if len(batch)!=64:
            raise ValueError('missing proof')
        for j,r in enumerate(batch):
            n,k = 1+j//2,LAYERS[j%2]
            old = trajectory[n-1]
            before,after = prior[k],old[k.split('_')[0]+'_rank']
            prior[k] = after
            cap,mode = choose(costs,policy,before,after)
            profile = costs[cap,mode]
            expected = (str(n),k,old['start'],old['end'],str(before),str(after),str(cap),
                        mode,profile['domain'],profile['constraints'])
            if tuple(r[f] for f in 'round layer start end input_rank output_rank rank mode domain constraints'.split())!=expected:
                raise ValueError('dispatch or trajectory mismatch')
            version = (seed,k,n if k=='out_proj' else 0)
            if (pins.setdefault((cap,mode),r['vk'])!=r['vk'] or
                versions.setdefault(version,r['commit'])!=r['commit'] or r['proof'] in proofs):
                raise ValueError('key, commitment or proof mismatch')
            proofs.add(r['proof'])
            for f in ('vk','proof','commit'):
                if len(bytes.fromhex(r[f]))!=32:
                    raise ValueError('digest')
            token = digest(['online-v1',seed,policy,n,k,r['start'],r['end'],before,after,cap,
                            mode,r['vk'],r['commit'],head])
            if token!=r['state']:
                raise ValueError('broken chain')
            head = digest([token,r['proof']])
            gen,verify,gate = (float(r[f]) for f in ('gen','verify','gate_ms'))
            if not (0<gen and 0<verify and gen+verify<=gate<math.inf and int(r['size'])==196):
                raise ValueError('measurement')
        run = totals[seed,policy]
        if (head!=run['head'] or int(run['rounds'])!=32 or
            not math.isclose(float(run['nll']),trajectory[-1]['nll'],abs_tol=1e-10) or
            not sum(float(r['gate_ms']) for r in batch)/1000<float(run['wall_s'])<math.inf):
            raise ValueError('invalid run')
    if len(set(pins.values()))!=4 or len(set(versions.values()))!=33*len(TRIALS):
        raise ValueError('unexpected version reuse')
    return groups,totals


def summary(rows,runs):
    groups,totals = validate(rows,runs)
    for s in (*TRIALS,'all'):
        times = []
        for policy in POLICIES:
            keys = [(seed,policy) for seed in TRIALS if s in (seed,'all')]
            batch = [r for key in keys for r in groups[key]]
            times.extend([sum(float(totals[key]['wall_s']) for key in keys),
                          *(sum(float(r[f]) for r in batch)/1000 for f in ('gen','verify','gate_ms'))])
        yield (s,len(batch),sum(int(r['rank'])==6 for r in batch),*times,
               1-times[4]/times[0],1-times[5]/times[1])


if __name__=='__main__':
    path = Path(sys.argv[1])
    rows = list(summary(records(path/'online.csv'),records(path/'online_runs.csv')))
    save(path,'online_summary.csv',['seed','proofs_per_policy','rank6_per_policy',
         *(p+'_'+f for p in POLICIES for f in ('wall_s','prove_s','verify_s','gate_s')),
         'wall_reduction','prove_reduction'],rows)
