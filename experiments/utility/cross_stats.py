"""Paired crossover analysis. The sampling unit is one complete seed trajectory."""
from collections import Counter
from math import comb
from pathlib import Path
import sys
import numpy as np

from cost import BASE,records,save
from crossover import BLOCK,N,POLICIES,PLAN,schedule
from live_stats import SUMMARY,audit,unique
from live_train import SCHEDULE,LAYERS

OUTCOMES = ('prove_s','wall_s')
CONTROLS = ('dense','shared','gated')
PAIRED = 'seed outcome control control_s fft_s saved_s saving'.split()
STATS = 'outcome control wins ties geo_saving ci_low ci_high sign_p holm_p stable'.split()


def balanced(entries):
    if len(entries)!=N:
        raise ValueError('seed count')
    for i in range(0,N,BLOCK):
        orders = [e['order'] for e in entries[i:i+BLOCK]]
        edges = Counter((a,b) for row in orders for a,b in zip(row,row[1:]))
        if any(sorted(col)!=sorted(POLICIES) for col in zip(*orders,strict=True)) or (
            edges!=Counter((a,b) for a in POLICIES for b in POLICIES if a!=b)):
            raise ValueError('unbalanced crossover')


def load(folder):
    return [records(folder/f'cross_{key}.csv') for key in ('rounds','proofs','runs')]


def replay(data):
    entries = schedule()
    balanced(entries)
    rounds,proofs,runs = data
    unique(runs,['shared_setup_s'])
    if len({p['proof'] for p in proofs})!=len(proofs):
        raise ValueError('reused proof')
    for mode in ('dense','shared'):
        for count in set(SCHEDULE):
            unique([p for p in proofs if p['mode']==mode and int(p['clients'])==count],['vk'])
    nr = len(SCHEDULE)
    plan = [(e['seed'],i,p) for e in entries for i,p in enumerate(e['order'],1)]
    for rows,k in zip(data,(nr,nr*len(LAYERS),1),strict=True):
        if [(int(r['seed']),int(r['period']),r['policy']) for r in rows]!=[t for t in plan for _ in range(k)]:
            raise ValueError('unexpected execution order')
    result = []
    for e in entries:
        seed,order = e['seed'],e['order']
        panels = [[r for r in rows if int(r['seed'])==seed] for rows in data]
        for i,row in enumerate(audit(*panels,seed=seed,order=order),1):
            result.append((seed,i,*row))
    return result


def paired(summary):
    lookup = {(row[0],row[2]):dict(zip(SUMMARY,row[2:],strict=True)) for row in summary}
    for key in OUTCOMES:
        for policy in CONTROLS:
            for entry in schedule():
                s = entry['seed']
                b,a = lookup[s,policy][key],lookup[s,'fft'][key]
                yield s,key,policy,b,a,b-a,1-a/b


def statistics(rows):
    # Descriptive seed bootstrap; balance within blocks couples the order assignments.
    draws = np.random.default_rng(34122).integers(N,size=(100000,N))
    items = []
    for key in OUTCOMES:
        for policy in CONTROLS:
            delta = np.array([np.log(r[4]/r[3]) for r in rows if r[1:3]==(key,policy)])
            if len(delta)!=N or not np.isfinite(delta).all():
                raise ValueError('incomplete contrasts')
            low,high = np.quantile(-np.expm1(delta[draws].mean(axis=1)),[.025,.975])
            wins,losses = int(sum(delta<0)),int(sum(delta>0))
            n = wins+losses
            p = min(1.,2*sum(comb(n,i) for i in range(min(wins,losses)+1))/2**n)
            items.append([key,policy,wins,N-n,-np.expm1(delta.mean()),low,high,p,'',''])
    primary = sorted([r for r in items if r[1]!='gated'],key=lambda r:r[7])
    adj = 0.
    for i,r in enumerate(primary):
        adj = min(1.,max(adj,(len(primary)-i)*r[7]))
        r[8:] = adj,int(adj<.05 and r[5]>0)
    return items


if __name__=='__main__':
    folder = Path(sys.argv[1])
    summary = replay(load(folder))
    pairs = list(paired(summary))
    save(folder,'cross_summary.csv',['seed','period',*SUMMARY],summary)
    save(folder,'cross_pairs.csv',PAIRED,pairs)
    save(folder,'cross_metrics.csv',STATS,statistics(pairs))
