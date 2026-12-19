"""Paired fresh-window comparisons, with training seeds as bootstrap units."""
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from analyze import save
from constrained import BASE
from generalize import SIZES, SPLITS, MODES
from spectrum_stats import retention


def variants(number):
    yield '-', 0, 'base', 'base'
    for split in SPLITS:
        for mode in MODES:
            for size in SIZES if mode != 'low4' else (64,):
                yield split, size, mode, 'fresh'
            if number == 2:
                yield split, 64, mode, 'frozen'
            if mode != 'full':
                yield split, 64, mode, 'random'


def load(folder):
    with (BASE/'constrained.csv').open() as f:
        keys = {(int(r['seed']), int(r['round']), r['layer']) for r in csv.DictReader(f)
                if r['choice'] != 'infeasible'}
    data = defaultdict(dict)
    with (folder/'generalize.csv').open() as f:
        for r in csv.DictReader(f):
            key = int(r['seed']), int(r['round']), r['layer']
            v = r['split'], int(r['size']), r['mode'], r['policy']
            row = tuple(float(r[k]) for k in ('kl', 'delta_nll', 'exact_nll'))
            if (v in data[key] or not np.isfinite(row).all() or row[0] <= 0
                    or not 0 <= int(r['squared_integer']) <= (4*65536**2)**2 // 500**2):
                raise ValueError((key, v))
            data[key][v] = row
    if set(data) != keys:
        raise ValueError('unexpected feasible set')
    for key, rows in data.items():
        if set(rows) != set(variants(key[1])) or len({r[2] for r in rows.values()}) != 1:
            raise ValueError(key)
    return data


def summarize(data):
    for layer in ('out_proj', 'v_proj', 'both'):
        for split, size, mode, policy in variants(2):
            if split != 'A':
                continue
            keys = [k for k in data if layer in (k[2], 'both') and (policy != 'frozen' or k[1] == 2)]
            base = np.array([data[k]['-', 0, 'base', 'base'] for k in keys])
            def values(n, m, p):
                return np.array([[data[k][s, n, m, p] for s in SPLITS] for k in keys])
            ref = values(64, 'full', 'fresh')[:, :, 0]
            trial = values(size, mode, policy)
            kl, delta = trial[:, :, 0], trial[:, :, 1]
            same = values(64, mode, 'fresh')[:, :, 0]
            gain = retention([k[0] for k in keys], base[:, 0], ref.mean(1), kl.mean(1))
            split_gain = (base[:, :1]-kl).sum(0)/(base[:, :1]-ref).sum(0)
            yield (layer, size, mode, policy, len(keys), kl.size, *gain, *split_gain,
                   (kl < base[:, :1]).sum(), (kl <= 1.1*ref).sum(), np.median(kl/ref),
                   np.quantile(kl/ref, .9), np.median(kl/same), np.quantile(kl/same, .9),
                   (kl <= 1.1*same).sum(), (delta < base[:, 1:2]).sum(), np.median(abs(delta)),
                   np.mean(delta-base[:, 1:2]))


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    save(folder, 'generalize_summary.csv', ['layer','size','mode','policy','panels','pairs',
         'gain_vs_full64','lo95','hi95','gain_A','gain_B','gain_C','kl_below_base',
         'within_full64_110pct','median_ratio_full64','p90_ratio_full64','median_ratio_fresh64',
         'p90_ratio_fresh64','within_fresh64_110pct','nll_below_base','median_abs_delta_nll',
         'mean_nll_change_vs_base'], summarize(load(folder)))
