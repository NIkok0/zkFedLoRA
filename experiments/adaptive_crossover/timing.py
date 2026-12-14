"""Matched comparisons for the width-32 rank-4 pilot. Times in microseconds."""
import csv
import random
import sys
from math import ceil
from pathlib import Path
from statistics import median

from analyze import ROOT, require, save

HEADER = 'clients trial position sse mode selected selector_ns setup_ms constraints prove_us verify_us bytes'.split()


def quantile(values, q):
    return sorted(values)[ceil(q * len(values))-1]


def summarize(rows):
    with (ROOT/'pairs.csv').open() as f:
        ref = {int(x['clients']): x for x in csv.DictReader(f)
               if (x['width'], x['rank'], x['output_rank']) == ('32','4','4')}
    require(len(rows) == 80, 'expected 40 pairs')
    rng = random.Random(271)
    summary = []
    for n in range(5, 9):
        group = [x for x in rows if int(x['clients']) == n]
        selected = ref[n]['selected']
        ratios, regret, overhead = [], [], []
        for trial in range(1, 11):
            pair = sorted([x for x in group if int(x['trial']) == trial], key=lambda x:x['mode'])
            require([x['mode'] for x in pair] == ['dense','low-rank'], (n,trial))
            for field in ('sse','selector_ns'):
                require(pair[0][field] == pair[1][field], field)
            for i, x in enumerate(pair):
                col = ('dense_constraints','gram_constraints')[i]
                require(x['constraints'] == ref[n][col] and x['selected'] == selected, 'wrong circuit')
                require(int(x['position']) == (n+trial+i)%2 and x['bytes'] == '164', 'order/size')
                require(min(int(x[f]) for f in ('prove_us','verify_us','setup_ms','sse')) > 0, 'bad measurement')
            d, g = [int(x['prove_us']) for x in pair]
            pick = g if selected == 'low-rank' else d
            ratios.append(d/g)
            regret.append(100*(pick/min(d,g)-1))
            overhead.append(int(pair[0]['selector_ns'])/(10*pick))
        boot = [median(rng.choices(ratios,k=10)) for _ in range(10000)]
        stats = [n, selected]
        for mode in ('dense','low-rank'):
            side = [x for x in group if x['mode'] == mode]
            for field in ('prove_us','verify_us'):
                values = [int(x[field]) for x in side]
                stats.extend([median(values), quantile(values,0.95)])
        stats.extend([round(x,6) for x in (median(ratios),quantile(boot,.025),quantile(boot,.975),
                                           median(regret),median(overhead))])
        stats.append(sum(x>1 for x in ratios))
        summary.append(stats)
    return summary


if __name__ == '__main__':
    if len(sys.argv) == 2:
        lines = Path(sys.argv[1]).read_text().splitlines()
        require('PASS' in lines and not any('FAIL' in x for x in lines), 'test failed')
        rows = [dict(zip(HEADER,s.split(',')[1:],strict=True)) for s in lines if s.startswith('TIME,')]
    else:
        with (ROOT/'timing.csv').open() as f:
            rows = list(csv.DictReader(f))
    results = summarize(rows)
    if len(sys.argv)==2:
        save('timing.csv',HEADER,[list(x.values()) for x in rows])
    cols = [f'{mode}_{step}_{p}_us' for mode in ('dense','gram')
            for step in ('prove','verify') for p in ('median','p95')]
    save('timing_summary.csv',['clients','selected',*cols,'dense_over_gram','ci_low','ci_high',
                               'median_regret_pct','median_selector_pct','gram_wins'],results)
    print((ROOT/'timing_summary.csv').read_text())
