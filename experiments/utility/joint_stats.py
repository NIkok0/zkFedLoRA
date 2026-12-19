"""P3.2.7 validate per-round decisions, report measured and sampled costs separately."""
import csv
import gzip
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from analyze import save, interval
from joint import MODES, SEEDS, LIMIT, GUARDS, Audit
from horizon import HEADER, CHECKS
from loop_stats import BOUND
from budget_stats import occupancy


def load(folder, name='joint', seeds=SEEDS, modes=MODES, reference='fixed',
         limits=None, fine_modes=()):
    data = defaultdict(list)
    file = folder/f'{name}.csv'
    with (file.open() if file.exists() else gzip.open(folder/f'{name}.csv.gz','rt')) as f:
        for r in csv.DictReader(f):
            key = int(r['seed']),r['group']
            n = int(r['round'])
            for field in HEADER[2:]+Audit.fields:
                if field in ('start','end') or (field in HEADER[-3:] and n not in CHECKS):
                    continue
                r[field] = (int if field in HEADER[:14]+Audit.fields[2:4]+Audit.fields[-2:] else float)(r[field])
                if not np.isfinite(r[field]):
                    raise ValueError(field)
            prev = data[key][-1] if data[key] else None
            valid = max(r['v_sq'],r['out_sq'])<=BOUND
            r['passes'] = int(valid and max(r['out_act'],r['v_act'])<=LIMIT)
            gate = valid and all(r[k+'_act'] <= (limits(key[1],k+'_proj') if limits
                                 else GUARDS.get(key[1],np.inf)) for k in ('out','v'))
            if (n!=len(data[key])+1 or (prev and prev['end']!=r['start'])
                or r['accepted']!=gate
                or (not r['accepted'] and r['start']!=r['end'])):
                raise ValueError((key,n))
            up,down = 0,0
            for k in ('out','v'):
                before = prev[k+'_rank'] if prev else 4
                after = r[k+'_rank']
                menu = range(4,9) if key[1] in fine_modes else (4,8)
                if (after not in menu or (r['accepted'] and r[k+'_lift']!=int(after>4))
                    or (not r['accepted'] and after!=before)):
                    raise ValueError((key,n,k))
                up += before*128*4*4
                down += after*128*4*4*r['accepted']
                r[k+'_proof_rank'] = max(before,after)
            if (up,down)!=(r['upload_bytes'],r['download_bytes']):
                raise ValueError('payload length')
            data[key].append(r)
    if set(data)!={(s,g) for s in seeds for g in modes}:
        raise ValueError('incomplete trajectories')
    for (s,g),rows in data.items():
        if len(rows)!=32 or rows[0]['start']!=data[s,reference][0]['start']:
            raise ValueError((s,g))
    return data


def summary(data):
    for g in MODES:
        runs = [data[s,g] for s in SEEDS]
        rows = [r for run in runs for r in run]
        kept = [r for r in rows if r['accepted']]
        occ = np.array([occupancy(run) for run in runs])
        act = [max(r['out_act'],r['v_act']) for r in kept]
        counts = [sum(r[k+'_proof_rank']==rank for r in kept for k in ('out','v')) for rank in (4,8)]
        yield (g,len(rows),len(kept),sum(r['passes'] for r in rows),*occ[:,:5].sum(0),
               occ[:,5].max(),np.median(act),np.quantile(act,.95),
               *(np.mean([run[n-1]['nll'] for run in runs]) for n in CHECKS),
               np.mean([np.exp(run[-1]['nll']) for run in runs]),np.mean([run[-1]['kl'] for run in runs]),
               *(sum(r[m] for r in rows) for m in ('train_cpu','agg_cpu','upload_bytes','download_bytes')),
               *counts)


def pairs(data):
    for g in MODES:
        for base in ('free','q95'):
            if g==base:
                continue
            for metric in ('nll','wide','payload','passes'):
                def value(s, policy):
                    rows = data[s,policy]
                    if metric=='nll':
                        return rows[-1]['nll']
                    if metric=='wide':
                        return occupancy(rows)[0]
                    if metric=='payload':
                        return sum(r['upload_bytes']+r['download_bytes'] for r in rows)
                    return sum(r['passes'] for r in rows)
                diffs = [(s,value(s,g)-value(s,base)) for s in SEEDS]
                yield (g,base,metric,*interval(diffs))


if __name__=='__main__':
    folder = Path(sys.argv[1])
    data = load(folder)
    save(folder,'joint_summary.csv',['group','rounds','accepted','pass_both','wide_rounds',
        'wide_projection_rounds','episodes','returns','still_wide','max_streak','median_act',
        'p95_act','nll16','nll32','ppl32','kl32','train_cpu_s','agg_cpu_s','up_bytes','down_bytes',
        'proofs4','proofs8'],summary(data))
    save(folder,'joint_pairs.csv',['group','baseline','metric','seeds','mean_change','lo95','hi95'],pairs(data))
