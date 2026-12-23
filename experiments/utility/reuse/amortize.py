"""Check paired traces and project repeated workload costs from measured events."""
import csv
import math
import sys
from pathlib import Path
from statistics import median
from paired import read, check, SEEDS, CAP, ARMS, LAYERS
from report import save


def audit(folder):
    result=[]
    for policy in CAP:
        for seed in SEEDS:
            prev=None
            heads=dict.fromkeys(ARMS,'genesis')
            ranks=dict.fromkeys(LAYERS,8)
            for n in range(1,5):
                rows=read(folder/f'{seed}-{policy}-{n}.json')
                heads=check(rows,seed,policy,n,prev,heads)
                for r in rows:
                    assert r['rank']==r['ci'] and r['out']==r['co']
                    assert r['ri']==ranks[r['layer']]
                    assert r['domain']>=r['constraints']>0
                for r in rows:
                    ranks[r['layer']]=r['ro']
                result.extend(rows)
                prev=rows[0]
    assert len(result)==len({r['proof'] for r in result})==len({r['state'] for r in result})==96
    return result


def shape(r):
    return (r['clients'],r['ci'],r['co'])


def runtime(r):
    return (r['gen']+r['verify'])/1000


def cross(startup_gap,saving):
    if saving<=0:
        return None
    return max(1,math.floor(startup_gap/saving)+1)


def prefix(a,b,gap):
    # First win and first round after the final non-win. Charge startup upfront.
    diffs=[runtime(y)-runtime(x) for x,y in zip(a,b,strict=True)]
    total=sum(diffs)
    first,last=None,None
    for j in range(1,13):
        gain=sum(diffs[:2*j])
        if total>0:
            cycles=max(0,math.floor((gap-gain)/total)+1)
            point=cycles*12+j
            first=point if first is None else min(first,point)
            if cycles:
                last=max(last or 0,point-12)
        elif gain>gap:
            first=first or j
    return first, (last or 0)+1 if total>0 else None


def admissions(rows,shapes,capacity):
    # Warm-up one block. The same suffix of distinct keys ends every block.
    cache=[]
    loads=0
    cost=0.
    missing=set()
    for period in range(2):
        for r in rows:
            s=shape(r)
            if s in cache:
                cache.remove(s)
            elif period:
                loads+=1
                t=shapes[s]['reload_s']
                if t is None:
                    missing.add(s)
                else:
                    cost+=t
            cache.append(s)
            cache=cache[-capacity:]
    return loads, None if missing else cost


def summarize(rows,folder):
    shapes={}
    probe=folder/'reload_probe.json'
    sample=read(probe) if probe.exists() else None
    if sample:
        assert len(sample['samples'])==3 and min(sample['samples'])>0
    for s in sorted(set(map(shape,rows))):
        g=[r for r in rows if shape(r)==s]
        assert len({(r['domain'],r['constraints'],r['mode']) for r in g})==1
        z=g[0]
        ts=[r['acquire_s'] for r in g if r['cache']=='reload']
        source='paired' if ts else 'unobserved'
        if not ts and sample and tuple(sample['shape'])==s:
            assert all(sample['info'][k]==z[k] for k in ('mode','constraints','domain','rank','out'))
            ts=sample['samples']
            source='separate probe'
        shapes[s]=dict(clients=s[0],ci=s[1],co=s[2],mode=z['mode'],domain=z['domain'],
                       constraints=z['constraints'],compile_s=z['compile'],setup_s=z['setup'],
                       keys=len({r['vk'] for r in g}),reload_source=source,reload_n=len(ts),reload_s=median(ts) if ts else None)
    save(folder/'shapes.csv',list(shapes.values()))
    summary,paired,thresholds,projections=[],[],[],[]
    for policy in CAP:
        groups=[[r for r in rows if (r['policy'],r['arm'])==(policy,arm)] for arm in ARMS]
        a,b=groups
        for x,y in zip(a,b,strict=True):
            assert all(x[k]==y[k] for k in ('binding','seed','round','layer','start','end','param','act','commit'))
            assert (x['wire']==y['wire'])==(shape(x)==shape(y))
        for arm,g in zip(ARMS,groups,strict=True):
            unique=sorted(set(map(shape,g)))
            loads,extra=admissions(g,shapes,3)
            comp=sum(shapes[s]['compile_s'] for s in unique)
            setup=sum(shapes[s]['setup_s'] for s in unique)
            summary.append(dict(policy=policy,arm=arm,proofs=len(g),shapes=len(unique),
                constraints=sum(r['constraints'] for r in g),compile_s=comp,setup_s=setup,
                startup_s=comp+setup,prove_s=sum(r['gen'] for r in g)/1000,
                verify_ms=sum(r['verify'] for r in g),warm_s=sum(map(runtime,g)),
                reloads_3=loads,reload_overhead_s=extra))
        d,p=summary[-2:]
        gap=d['startup_s']-p['startup_s']
        saving=p['warm_s']-d['warm_s']
        first,stable=prefix(a,b,gap)
        by_seed=[]
        for seed in SEEDS:
            x,y=[sum(runtime(r) for r in g if r['seed']==seed) for g in groups]
            by_seed.append(y-x)
            paired.append(dict(policy=policy,seed=seed,dynamic_s=x,padded_s=y,saving_s=y-x,
                leave_one_out_saving_per_12=(saving-(y-x))*1.5,
                leave_one_out_blocks=cross(gap,(saving-(y-x))*1.5)))
        lru=None if None in (d['reload_overhead_s'],p['reload_overhead_s']) else saving+p['reload_overhead_s']-d['reload_overhead_s']
        thresholds.append(dict(policy=policy,startup_gap_s=gap,saving_per_12_s=saving,
            dynamic_wins=sum(v>0 for v in by_seed),first_block=cross(gap,saving),
            first_round=first,stable_round=stable,lru3_saving_per_12_s=lru,
            setup_only_block=cross(d['setup_s']-p['setup_s'],saving)))
        k=cross(gap,saving)
        for count in sorted({1,5,10,25,50,100,500,1000}|({max(1,k-1),k} if k else set())):
            projections.append(dict(policy=policy,blocks=count,rounds=12*count,
                dynamic_s=d['startup_s']+count*d['warm_s'],padded_s=p['startup_s']+count*p['warm_s']))
    for name,table in [('summary',summary),('paired',paired),('thresholds',thresholds),('projection',projections)]:
        save(folder/(name+'.csv'),table)
        if name!='projection':
            print((folder/(name+'.csv')).read_text())


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    folder=Path(sys.argv[1])
    summarize(audit(folder),folder)
