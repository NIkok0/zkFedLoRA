"""Paired endpoint and numerical diagnostics for P3.2.5."""
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np

from analyze import interval, save
from horizon import GROUPS, SEEDS, CHECKS, HEADER
from loop_stats import BOUND


def load(folder, caps=None):
    data = defaultdict(list)
    spent = defaultdict(int)
    groups = GROUPS if caps is None else tuple(caps)
    file = 'horizon.csv' if caps is None else 'budget.csv'
    with (folder/file).open() as f:
        for r in csv.DictReader(f):
            key = int(r['seed']), r['group']
            n = int(r['round'])
            for name in HEADER[2:]:
                if name not in ('start','end'):
                    if name in HEADER[-3:] and n not in CHECKS:
                        if r[name]:
                            raise ValueError(name)
                        continue
                    r[name] = int(r[name]) if name in HEADER[:14] else float(r[name])
                    if not np.isfinite(r[name]):
                        raise ValueError(name)
            prior = data[key][-1] if data[key] else None
            accepted = max(r['out_sq'],r['v_sq']) <= BOUND
            if caps is not None and accepted and (r['out_lift'] or r['v_lift']):
                accepted = spent[key] < caps[key[1]]
                spent[key] += int(accepted)
            if (n != len(data[key])+1 or r['accepted'] != accepted
                    or min(r['out_sq'],r['v_sq']) < 0
                    or (prior and prior['end'] != r['start'])
                    or (not accepted and r['start'] != r['end'])):
                raise ValueError((key,n))
            for layer in ('out','v'):
                lift, rank = r[layer+'_lift'], r[layer+'_rank']
                needed = r[layer+'_min']
                if (lift not in (0,1) or (lift and caps is None and key[1] != 'adaptive') or
                        (accepted and (rank != 4+4*lift or rank < needed)) or
                        (not accepted and rank != (prior[layer+'_rank'] if prior else 4))):
                    raise ValueError((key,n,layer))
            data[key].append(r)
    if set(data) != {(s,g) for s in SEEDS for g in groups}:
        raise ValueError('missing trajectories')
    for (s,g), rows in data.items():
        if len(rows) != 32 or rows[0]['start'] != data[s,groups[0]][0]['start']:
            raise ValueError((s,g))
    return data


def endpoints(data):
    for n in CHECKS:
        for group in GROUPS:
            histories = [data[s,group][:n] for s in SEEDS]
            flat = [r for rs in histories for r in rs]
            losses = [rs[-1]['nll'] for rs in histories]
            yield (n, group, len(flat), sum(r['accepted'] for r in flat),
                   sum(all(r['accepted'] for r in rs) for rs in histories),
                   sum(max(r['out_min'],r['v_min'])>4 for r in flat),
                   sum(max(r['out_min'],r['v_min'])>8 for r in flat),
                   sum(max(r['out_lift'],r['v_lift']) for r in flat),
                   sum(max(r['out_rank'],r['v_rank'])==8 for r in flat),
                   np.mean(losses), np.mean(np.exp(losses)), np.mean([rs[-1]['kl'] for rs in histories]))


def comparisons(data):
    for n in CHECKS:
        for g,b in [('rebalance','balanced'),('rebalance','hybrid'),('post','rebalance'),
                    ('adaptive','rebalance'),('adaptive','balanced')]:
            for metric in ('nll','rejected','kl'):
                def value(s, mode):
                    hist = data[s,mode][:n]
                    return sum(1-r['accepted'] for r in hist) if metric == 'rejected' else hist[-1][metric]
                pairs = [(s, value(s,g)-value(s,b)) for s in SEEDS]
                yield (n, g, b, metric, sum(d < 0 for _,d in pairs), sum(d == 0 for _,d in pairs),
                       sum(d > 0 for _,d in pairs), *interval(pairs))


def factors(data):
    for group in GROUPS:
        for layer in ('out','v'):
            rows = [r for s in SEEDS for r in data[s,group] if r['accepted']]
            def col(name):
                return np.array([r[layer+'_'+name] for r in rows])
            ratio = col('b')/col('a')
            cond = np.maximum(col('cond_b'),col('cond_a'))
            yield (group, layer, len(rows), np.median(col('b')), np.median(col('a')),
                   np.median(np.maximum(ratio,1/ratio)), np.median(cond), np.quantile(cond,.9))


def transitions(data):
    for seed in SEEDS:
        rows = data[seed, 'adaptive']
        for layer in ('out','v'):
            ranks = [4]+[r[layer+'_rank'] for r in rows]
            yield (seed, layer, ranks.index(8) if 8 in ranks else '', ranks.count(8),
                   sum(a == 8 and b == 4 for a,b in zip(ranks,ranks[1:])), ranks[-1])


def common_kl(data):
    for n in CHECKS:
        pairs = [(data[s,'rebalance'][n-1], data[s,'balanced'][n-1]) for s in SEEDS]
        ratios = [a['kl']/b['kl'] for a,b in pairs if a['accepted'] and b['accepted']]
        yield (n, len(ratios), sum(x<1 for x in ratios), np.median(ratios))


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    data = load(folder)
    save(folder, 'horizon_summary.csv', ['round','group','attempts','accepted','all_accepted_seeds',
         'rank4_impossible','rank8_impossible','lift_attempts','rounds_ending_rank8',
         'mean_nll','mean_ppl','mean_local_kl'], endpoints(data))
    save(folder, 'horizon_pairs.csv', ['round','group','baseline','metric','lower','equal','higher',
         'seeds','mean_difference','lo95','hi95'], comparisons(data))
    save(folder, 'horizon_factors.csv', ['group','layer','accepted','median_b','median_a',
         'median_norm_imbalance','median_max_cond','p90_max_cond'], factors(data))
    save(folder, 'horizon_ranks.csv', ['seed','layer','first_rank8','rounds_rank8',
         'returns_to_rank4','final_rank'], transitions(data))
    save(folder, 'horizon_kl.csv', ['round','both_accepted','lower_kl','median_kl_ratio'],
         common_kl(data))
