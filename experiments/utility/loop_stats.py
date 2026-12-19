"""Validate closed-loop continuity and summarize paired seed outcomes."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from analyze import interval, save
from closed_loop import GROUPS, LAYERS, ROUNDS, refresh
from constrained import BASE

BOUND = (4*65536**2)**2 // 500**2


def load(folder):
    seeds = json.loads((BASE/'config.json').read_text())['seeds']
    data = {(s,g): [] for s in seeds for g in GROUPS}
    with (folder/'loop.csv').open() as f:
        for r in csv.DictReader(f):
            for k in ('seed','round','accepted','out_sq','v_sq','out_min_rank','v_min_rank',
                      'out_refresh','v_refresh'):
                r[k] = int(r[k])
            for k in ('ppl','nll','kl','initial_nll','exact_nll'):
                r[k] = float(r[k])
                if not np.isfinite(r[k]):
                    raise ValueError(k)
            data[r['seed'], r['group']].append(r)
    for (s, g), rows in data.items():
        if len(rows) != ROUNDS:
            raise ValueError((s,g))
        for n, r in enumerate(rows, 1):
            prior = rows[n-2] if n > 1 else None
            accepted = max(r['out_sq'], r['v_sq']) <= BOUND
            if (n != r['round'] or r['accepted'] != accepted or r['kl'] < 0
                    or min(r['out_sq'], r['v_sq']) < 0
                    or (accepted and max(r['out_min_rank'], r['v_min_rank']) > 4)
                    or [r['out_refresh'], r['v_refresh']] != [refresh(g,k,n) for k in LAYERS]
                    or (prior and prior['end_id'] != r['start_id'])
                    or (not accepted and r['start_id'] != r['end_id'])):
                raise ValueError((s,g,n))
            if not accepted:
                np.testing.assert_allclose(r['nll'], prior['nll'] if prior else r['initial_nll'],
                                           atol=1e-12, rtol=0)
            np.testing.assert_allclose(r['ppl'], np.exp(r['nll']), rtol=1e-12)
        for k in ('start_id','initial_nll','exact_nll'):
            if rows[0][k] != data[s,'factor'][0][k]:
                raise ValueError((s,g,k))
    return data


def summary(data):
    for g in GROUPS:
        runs = [rows for (s, mode), rows in data.items() if g == mode]
        all_rows = [r for run in runs for r in run]
        accepted = [r for r in all_rows if r['accepted']]
        rank = [max(r['out_min_rank'],r['v_min_rank']) for r in all_rows]
        yield (g, len(runs), len(all_rows), len(accepted), len(all_rows)-len(accepted),
               sum(k>4 for k in rank), sum(k>8 for k in rank), max(rank),
               sum(all(r['accepted'] for r in run) for run in runs),
               sum(r['out_refresh']+r['v_refresh'] for r in all_rows),
               np.mean([run[0]['initial_nll'] for run in runs]),
               np.mean([run[-1]['nll'] for run in runs]),
               np.mean([run[-1]['ppl'] for run in runs]),
               np.mean([sum(r['kl'] for r in run) for run in runs]),
               np.mean([r['kl'] for r in accepted]))


def paired(data):
    seeds = sorted({s for s, g in data})
    for g in GROUPS:
        for baseline in ('factor','balanced','full','refresh','hybrid'):
            if g == baseline:
                continue
            for metric in ('nll', 'sum_kl', 'rejections'):
                def measure(run):
                    if metric == 'nll':
                        return run[-1]['nll']
                    if metric == 'sum_kl':
                        return sum(r['kl'] for r in run)
                    return sum(1-r['accepted'] for r in run)
                d = [(s, measure(data[s,g])-measure(data[s,baseline])) for s in seeds]
                yield (g, baseline, metric, sum(x<0 for _,x in d), sum(x==0 for _,x in d),
                       sum(x>0 for _,x in d), *interval(d))


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    data = load(folder)
    save(folder, 'loop_summary.csv', ['group','seeds','rounds','accepted','rejected',
         'rank4_impossible','rank8_impossible','max_min_rank','all_rounds_accepted',
         'projection_refreshes','mean_initial_nll','mean_final_nll','mean_final_ppl',
         'mean_sum_local_kl','mean_accepted_local_kl'], summary(data))
    save(folder, 'loop_pairs.csv', ['group','baseline','metric','lower','equal','higher',
         'seeds','mean_change','lo95','hi95'], paired(data))
