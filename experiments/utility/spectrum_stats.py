"""Summarize KL improvement retained relative to P3.1 parameter selection."""
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from analyze import METHODS, panels, save
from constrained import BASE
from spectrum import MODES


def retention(seeds, baseline, full, trial):
    # Ratio of paired sums; resample whole seeds, keeping rounds and layers together.
    gains = defaultdict(lambda: np.zeros(2))
    for seed, b, f, t in zip(seeds, baseline, full, trial, strict=True):
        gains[seed] += (b-t, b-f)
    x = np.array([gains[s] for s in sorted(gains)])
    if np.any(x[:, 1] <= 0):
        raise ValueError('nonpositive seed-level full KL improvement')
    draw = np.random.default_rng(322).integers(len(x), size=(10000, len(x)))
    boot = x[draw].sum(axis=1)
    return (x[:, 0].sum()/x[:, 1].sum(),
            *np.quantile(boot[:, 0]/boot[:, 1], [.025, .975]))


def load(folder):
    old = panels(BASE)
    groups = defaultdict(dict)
    with (folder/'spectrum.csv').open() as f:
        for r in csv.DictReader(f):
            key = int(r['seed']), int(r['round']), r['layer']
            mode = r['mode']
            if mode not in MODES or mode in groups[key]:
                raise ValueError((key, mode))
            if r['choice'] == 'infeasible':
                groups[key][mode] = None
                continue
            row = {k: float(r[k]) for k in ('frobenius', 'proxy', 'activation', 'kl',
                                            'delta_nll', 'abs_delta_nll')}
            if not np.isfinite(list(row.values())).all() or row['frobenius'] > .002:
                raise ValueError(key)
            groups[key][mode] = row
    if set(groups) != set(old):
        raise ValueError('incomplete or unknown panels')
    feasible = {}
    for key, group in groups.items():
        options = [old[key][m] for m in METHODS if old[key][m]['within_bound']]
        if set(group) != set(MODES) or any((r is not None) != bool(options) for r in group.values()):
            raise ValueError(key)
        if options:
            group['base'] = min(options, key=lambda x: x['frobenius'])
            feasible[key] = group
    return feasible


def summarize(groups):
    for layer in ('out_proj', 'v_proj', 'both'):
        keys = [k for k in groups if layer in ('both', k[2])]
        def values(mode, metric='kl'):
            return np.array([groups[k][mode][metric] for k in keys])
        base, full = values('base'), values('full')
        for mode in MODES:
            kl = values(mode)
            yield (layer, mode, len(keys), *retention([k[0] for k in keys], base, full, kl),
                   (kl < base).sum(), np.median(kl), np.median(kl/full), np.quantile(kl/full, .9),
                   (kl/full <= 1.1).sum(), np.median(values(mode, 'activation')),
                   np.median(values(mode, 'abs_delta_nll')),
                   (values(mode, 'delta_nll') < values('base', 'delta_nll')).sum(),
                   values(mode, 'frobenius').max())


if __name__ == '__main__':
    path = Path(sys.argv[1])
    save(path, 'spectrum_summary.csv', ['layer', 'mode', 'panels', 'kl_gain_retained',
         'lo95', 'hi95', 'kl_below_base', 'median_kl', 'median_kl_ratio_full',
         'p90_kl_ratio_full', 'kl_within_110pct_full', 'median_activation', 'median_abs_delta_nll',
         'nll_below_base', 'max_frobenius'], summarize(load(path)))
