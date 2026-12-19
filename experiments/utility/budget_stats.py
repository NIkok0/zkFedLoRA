"""Count actual projection occupancy, including frozen models on rejected rounds."""
from itertools import groupby
from pathlib import Path
import sys

import numpy as np

from analyze import interval, save
from budget import POLICIES
from constrained import BASE
from horizon import SEEDS, CHECKS
from horizon_stats import load
from loop_stats import BOUND

MODES = ('rebalance','adaptive',*POLICIES)


def combined(folder):
    data = load(BASE)
    data.update(load(folder, {g:p[1] for g,p in POLICIES.items()}))
    for s in SEEDS:
        for g in POLICIES:
            for a,b in zip(data[s,g],data[s,'adaptive']):
                if a['start'] != b['start']:
                    raise ValueError('drift before first intervention')
                if a['out_lift'] or a['v_lift']:
                    break
                if a['end'] != b['end']:
                    raise ValueError('inconsistent prefix')
    return data


def occupancy(rows):
    active = [max(r['out_rank'],r['v_rank']) == 8 for r in rows]
    lengths = [len(list(part)) for value,part in groupby(active) if value]
    wide = sum((r['out_rank']==8)+(r['v_rank']==8) for r in rows)
    return (sum(active), wide, len(lengths), len(lengths)-int(active[-1]),
            int(active[-1]), max(lengths, default=0))


def summary(data):
    for n in CHECKS:
        for group in MODES:
            runs = [data[s,group][:n] for s in SEEDS]
            flat = [r for rows in runs for r in rows]
            occ = np.array([occupancy(rows) for rows in runs])
            admitted = sum(r['accepted']*max(r['out_lift'],r['v_lift']) for r in flat)
            blocked = sum(not r['accepted'] and max(r['out_sq'],r['v_sq'])<=BOUND for r in flat)
            losses = [run[-1]['nll'] for run in runs]
            yield (n,group,len(flat),sum(r['accepted'] for r in flat),blocked,admitted,
                   *occ[:,:5].sum(0),occ[:,5].max(),np.mean(losses),np.exp(losses).mean(),
                   np.mean([r[-1]['kl'] for r in runs]))


def comparisons(data):
    for group in POLICIES:
        for baseline in ('rebalance','adaptive'):
            for metric in ('nll','wide_rounds','accepted'):
                def value(s,g):
                    rows = data[s,g]
                    if metric == 'nll':
                        return rows[-1]['nll']
                    if metric == 'wide_rounds':
                        return occupancy(rows)[0]
                    return sum(r['accepted'] for r in rows)
                pairs = [(s,value(s,group)-value(s,baseline)) for s in SEEDS]
                yield (group,baseline,metric,sum(d<0 for _,d in pairs),sum(d==0 for _,d in pairs),
                       sum(d>0 for _,d in pairs),*interval(pairs))


if __name__ == '__main__':
    out = Path(sys.argv[1])
    data = combined(out)
    save(out,'budget_summary.csv',['round','group','attempts','accepted','quota_rejected',
         'rank8_admitted','rank8_rounds','rank8_projection_rounds','episodes','returns',
         'still_wide','max_streak','mean_nll','mean_ppl','mean_local_kl'],summary(data))
    save(out,'budget_pairs.csv',['group','baseline','metric','lower','equal','higher',
         'seeds','mean_difference','lo95','hi95'],comparisons(data))
