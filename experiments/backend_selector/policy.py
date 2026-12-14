"""Offline P2.7.3 policy. Positive log ratios favor Gram."""
import math
from statistics import median

import numpy as np

CALIBRATION = {(16, 2): (3, 5, 6, 7, 10, 14), (16, 4): (2, 3, 5, 8),
               (32, 4): (4, 6, 7, 9)}
HOLDOUT = {(32, 2): (10, 14, 15, 18), (32, 8): (2, 3, 4, 5)}
FEATURES = ['constraints', 'fft_work', 'g1_abk', 'g2_b', 'offset']
RIDGE = 0.01
MARGIN = 1.02
MODES = ('dense', 'low-rank')


def features(row):
    # G1.Z always has domain-1 elements. Avoid counting the domain twice.
    d = row['domain']
    return (row['constraints'], d * math.log2(d),
            row['a'] + row['b'] + row['k'], row['g2'])


def difference(dense, gram):
    return [math.log(a/b) for a,b in zip(features(dense), features(gram))] + [1.0]


def shapes(grid):
    return [(d,r,n) for (d,r),counts in grid.items() for n in counts]


def fit(groups):
    x, y = [], []
    for key in shapes(CALIBRATION):
        pairs = groups[key]
        x.append(difference(*pairs[0]))
        y.append(median(math.log(d['prove_us']/g['prove_us']) for d,g in pairs))
    x = np.asarray(x)
    return np.linalg.solve(x.T @ x + RIDGE*np.eye(x.shape[1]), x.T @ y).tolist()


def select(coefficients, dense, gram, v1):
    ratio = math.exp(sum(a*b for a,b in zip(coefficients, difference(dense,gram),strict=True)))
    mode = v1 if 1/MARGIN <= ratio <= MARGIN else ('low-rank' if ratio>1 else 'dense')
    return mode, ratio
