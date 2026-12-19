"""Paired comparisons against the archived P3.1 candidate menu."""
import csv
from pathlib import Path
import sys

import numpy as np

from analyze import METHODS, interval, panels, save
from constrained import BASE

METRICS = ('frobenius', 'activation', 'kl', 'abs_delta_nll', 'delta_nll')


def paired(folder):
    old = panels(BASE)
    rows = []
    with (folder / 'constrained.csv').open() as f:
        for r in csv.DictReader(f):
            key = int(r['seed']), int(r['round']), r['layer']
            menu = old.pop(key)
            feasible = [menu[m] for m in METHODS if menu[m]['within_bound']]
            if r['choice'] == 'infeasible':
                if feasible or float(r['rank_floor']) <= .002:
                    raise ValueError(key)
                continue
            new = {m: float(r[m]) for m in METRICS}
            if not np.isfinite(list(new.values())).all() or new['frobenius'] > .002:
                raise ValueError(key)
            for score in ('frobenius', 'activation'):
                ref = min(feasible, key=lambda x: x[score])
                if new['activation'] > ref['activation'] * (1+1e-9):
                    raise ValueError(key)
                rows.append((key, score, ref, new))
            rows.append((key, 'unbounded_fit', menu['fit_activation'], new))
    if old:
        raise ValueError('incomplete panel set')
    return rows


def summary(rows):
    for layer in ('out_proj', 'v_proj', 'both'):
        for score in ('frobenius', 'activation', 'unbounded_fit'):
            data = [(k[0], a, b) for k, s, a, b in rows
                    if (layer == 'both' or layer == k[2]) and s == score]
            for metric in METRICS:
                a, b = (np.array([p[i][metric] for p in data]) for i in (1, 2))
                same = np.isclose(a, b, rtol=1e-10, atol=1e-15)
                diff = b - a
                ratio = np.median(b/a) if metric != 'delta_nll' and np.all(a > 0) else ''
                yield (layer, score, metric, len(data), ((diff < 0) & ~same).sum(), same.sum(),
                       ((diff > 0) & ~same).sum(), np.median(a), np.median(b), ratio,
                       *interval([(p[0], d) for p, d in zip(data, diff)]))


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    save(folder, 'comparison.csv', ['layer', 'p31_reference', 'metric', 'panels', 'lower',
         'equal', 'higher', 'old_median', 'new_median', 'median_paired_ratio', 'seeds',
         'seed_mean_change', 'lo95', 'hi95'], summary(paired(folder)))
