"""Paired comparisons to the unscaled anchor, resampling whole training seeds."""
import csv
from pathlib import Path
import sys

import numpy as np

from analyze import interval, save
from loop_stats import BOUND
from scale import PACKETS, SCALES, SEEDS, LAYERS


def load(folder):
    rows = {}
    with (folder/'scale.csv').open() as f:
        for r in csv.DictReader(f):
            key = int(r.pop('seed')), int(r.pop('round')), r.pop('layer'), float(r.pop('scale'))
            row = {k:float(v) for k,v in r.items()}
            if (key in rows or not np.isfinite(list(row.values())).all() or row['product_shift']
                    or row['loss_shift']>1e-12 or row['accepted'] != (int(r['sq'])<=BOUND)):
                raise ValueError(key)
            rows[key] = row
    if set(rows) != {(s,n,k,t) for s in SEEDS for n in PACKETS for k in LAYERS for t in SCALES}:
        raise ValueError('unexpected panel set')
    return rows


def summarize(rows):
    for layer in (*LAYERS,'both'):
        for t in sorted(SCALES):
            pairs = [(s, r, rows[s,n,k,1.]) for (s,n,k,x),r in rows.items()
                     if x == t and layer in (k,'both')]
            def ratio(metric):
                return np.median([r[metric]/base[metric] for _,r,base in pairs])
            change = [(s,r['accepted']-base['accepted']) for s,r,base in pairs]
            yield (layer,t,len(pairs),*(ratio(m) for m in ('grad_a','grad_b','step1_move',
                   'step2_move','mean_move','floor4')), sum(int(r['accepted']) for _,r,_ in pairs),
                   sum(r['floor4']>.002 for _,r,_ in pairs),sum(x<0 for _,x in change),
                   sum(x>0 for _,x in change), *interval(change))


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    save(folder,'scale_summary.csv',['layer','scale','pairs','grad_a_ratio','grad_b_ratio',
         'step1_ratio','step2_ratio','mean_move_ratio','floor4_ratio','accepted',
         'rank4_impossible','lost','rescued','seeds','acceptance_change','lo95','hi95'],
         summarize(load(folder)))
