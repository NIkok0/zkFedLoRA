"""Within-panel correlations with seed-clustered intervals. NumPy only."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

SCORES = ('frobenius', 'activation', 'diagonal', 'low8')
OUTCOMES = ('kl', 'abs_delta_nll', 'delta_nll')
METHODS = ('factor', 'balanced', 'aligned', 'fit_activation', 'fit_diagonal', 'fit_low8')
CONTROLS = tuple(f'random_{j}' for j in range(8))


def rank(x):
    x = np.asarray(x)
    return (x[None, :] < x[:, None]).sum(1) + 0.5 * (x[None, :] == x[:, None]).sum(1)


def rho(x, y):
    a, b = rank(x), rank(y)
    a -= a.mean()
    b -= b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den else np.nan


def panels(folder):
    cfg = json.loads((folder / 'config.json').read_text())
    if sorted(cfg['calibration_slots'] + cfg['test_slots']) != list(range(128)):
        raise ValueError('overlapping or incomplete evaluation split')
    groups = defaultdict(dict)
    with (folder / 'observations.csv').open() as f:
        for row in csv.DictReader(f):
            key = (int(row.pop('seed')), int(row.pop('round')), row.pop('layer'))
            method = row.pop('method')
            data = {name: float(value) for name, value in row.items()}
            if method in groups[key] or not np.isfinite(list(data.values())).all():
                raise ValueError('duplicate or non-finite observation')
            groups[key][method] = data
    expected = {(s, n, layer) for s in cfg['seeds'] for n in range(1, cfg['rounds'] + 1)
                for layer in ('out_proj', 'v_proj')}
    if set(groups) != expected:
        raise ValueError('missing or unexpected panel')
    for k, g in groups.items():
        if set(g) != set(METHODS + CONTROLS):
            raise ValueError(f'missing method in {k}')
        if len({v['exact_nll'] for v in g.values()}) != 1:
            raise ValueError('reference drift')
        if not np.allclose([g[m]['frobenius'] for m in CONTROLS], g['factor']['frobenius'],
                           rtol=1e-10, atol=1e-15):
            raise ValueError('matched-norm failure')
    return groups


def interval(pairs):
    # Each seed is resampled with its two rounds together. Equal seed weights.
    by_seed = defaultdict(list)
    for seed, value in pairs:
        if np.isfinite(value):
            by_seed[seed].append(value)
    if not by_seed:
        return (0, '', '', '')
    means = np.array([np.mean(by_seed[k]) for k in sorted(by_seed)])
    boot = np.random.default_rng(31002).choice(means, (10000, len(means))).mean(axis=1)
    return (len(means), means.mean(), *np.quantile(boot, [0.025, 0.975]))


def correlations(groups):
    for layer in ('out_proj', 'v_proj'):
        for scope in ('q16', 'within_bound', 'original', 'random'):
            for outcome in OUTCOMES:
                values = defaultdict(list)
                for (seed, _, name), panel in groups.items():
                    if name != layer:
                        continue
                    methods = {'random': CONTROLS, 'original': METHODS[:3]}.get(scope, METHODS)
                    rows = [panel[m] for m in methods if scope != 'within_bound' or panel[m]['within_bound']]
                    if len(rows) < 3:
                        continue
                    # The random controls have constant norms by construction.
                    scores = SCORES[1:] if scope == 'random' else SCORES
                    y = [r[outcome] for r in rows]
                    corr = {s: rho([r[s] for r in rows], y) for s in scores}
                    if scope != 'random':
                        corr['activation_minus_frobenius'] = corr['activation'] - corr['frobenius']
                    corr['low8_minus_activation'] = corr['low8'] - corr['activation']
                    for metric, r in corr.items():
                        if np.isfinite(r):
                            values[metric].append((seed, r))
                for metric, pairs in values.items():
                    yield (layer, scope, outcome, metric, len(pairs), *interval(pairs))


def summaries(groups):
    for layer in ('out_proj', 'v_proj'):
        panels_here = [p for (_, _, l), p in groups.items() if l == layer]
        for method in METHODS:
            rows = [p[method] for p in panels_here]
            cols = SCORES + OUTCOMES + ('nll', 'ppl')
            yield (layer, method, len(rows), int(sum(r['within_bound'] for r in rows)),
                   sum(r['kl'] < p['balanced']['kl'] for r, p in zip(rows, panels_here)),
                   *(np.median([r[c] for r in rows]) for c in cols))


def controls(groups):
    for key, panel in groups.items():
        rows = [panel[m] for m in CONTROLS]
        kl = [r['kl'] for r in rows]
        yield (*key, panel['factor']['frobenius'], np.ptp([r['frobenius'] for r in rows]),
               min(kl), max(kl), max(kl)/min(kl) if min(kl) > 0 else '',
               np.ptp([r['delta_nll'] for r in rows]))


def across_seeds(groups):
    # Descriptive sensitivity check: hold method, layer and round fixed.
    for layer in ('out_proj', 'v_proj'):
        for number in sorted({k[1] for k in groups}):
            for method in METHODS:
                rows = [p[method] for (_, r, l), p in groups.items() if l == layer and r == number]
                for outcome in OUTCOMES:
                    y = [r[outcome] for r in rows]
                    yield (layer, number, method, outcome, len(y),
                           *(rho([r[k] for r in rows], y) for k in SCORES))


def selections(groups):
    # All scores use the same candidate menu; break ties by the fixed method order.
    for key, panel in groups.items():
        for scope in ('q16', 'within_bound'):
            menu = [m for m in METHODS if scope == 'q16' or panel[m]['within_bound']]
            if not menu:
                continue
            for score in SCORES:
                winner = min(menu, key=lambda m: panel[m][score])
                row = panel[winner]
                yield (*key, scope, len(menu), score, winner, row['frobenius'], row['kl'],
                       row['abs_delta_nll'], row['delta_nll'], min(panel[m]['kl'] for m in menu))


def decisions(groups):
    paired = defaultdict(lambda: defaultdict(dict))
    for seed, number, layer, scope, size, score, _, _, kl, magnitude, delta, _ in selections(groups):
        if size >= 2:
            paired[layer, scope][seed, number][score] = (kl, magnitude, delta)
    for (layer, scope), panels_here in paired.items():
        for i, outcome in enumerate(OUTCOMES):
            baseline = np.array([p['frobenius'][i] for p in panels_here.values()])
            for score in SCORES[1:]:
                alt = np.array([p[score][i] for p in panels_here.values()])
                yield (layer, scope, outcome, score, len(alt), (alt < baseline).sum(),
                       (alt == baseline).sum(), (alt > baseline).sum(),
                       np.median(baseline), np.median(alt))


def save(folder, file, header, rows):
    with (folder / file).open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)


def analyze(folder):
    groups = panels(folder)
    save(folder, 'decisions.csv', ['layer', 'scope', 'outcome', 'score', 'panels', 'lower',
         'equal', 'higher', 'frobenius_choice_median', 'score_choice_median'], decisions(groups))
    save(folder, 'across_seeds.csv', ['layer', 'round', 'method', 'outcome', 'seeds', *SCORES],
         across_seeds(groups))
    save(folder, 'selections.csv', ['seed', 'round', 'layer', 'scope', 'eligible', 'score', 'chosen',
         'frobenius', 'kl', 'abs_delta_nll', 'delta_nll', 'minimum_kl'], selections(groups))
    save(folder, 'correlations.csv',
         ['layer', 'scope', 'outcome', 'metric', 'panels', 'seeds', 'mean_rho_or_difference', 'lo95', 'hi95'],
         correlations(groups))
    save(folder, 'methods.csv', ['layer', 'method', 'panels', 'within_bound', 'kl_wins_vs_balanced',
         *SCORES, *OUTCOMES, 'nll', 'ppl'], summaries(groups))
    save(folder, 'matched.csv', ['seed', 'round', 'layer', 'target_norm', 'norm_spread',
         'min_kl', 'max_kl', 'kl_ratio', 'nll_spread'], controls(groups))


if __name__ == '__main__':
    analyze(Path(sys.argv[1]))
