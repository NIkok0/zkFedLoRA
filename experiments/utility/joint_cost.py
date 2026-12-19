"""Summarize CLI measurements separately from projected per-trajectory totals."""
import csv
from pathlib import Path
import sys

import numpy as np

from analyze import save
from joint_stats import load, MODES


def costs(folder):
    samples = {}
    with (folder/'proof_cost.csv').open() as f:
        for r in csv.DictReader(f):
            key = int(r['input_rank']),int(r['output_rank'])
            if int(r['circuit_rank']) != max(key):
                raise ValueError(key)
            samples.setdefault(key,[]).append([float(r['prove_cli_ms']),float(r['verify_cli_ms']),
                                               int(r['proof_bytes'])])
    if set(samples)!={(4,4),(4,8),(8,4),(8,8)} or any(len(x)!=3 for x in samples.values()):
        raise ValueError('incomplete measurements')
    return {k:np.median(v,axis=0) for k,v in samples.items()}


def projected(data,medians):
    for group in MODES:
        counts = {k:0 for k in sorted(medians)}
        for (_,g),rows in data.items():
            if g!=group:
                continue
            ranks = dict(out=4,v=4)
            for row in rows:
                if row['accepted']:
                    for layer in ranks:
                        k = row[layer+'_rank']
                        counts[ranks[layer],k] += 1
                        ranks[layer] = k
        totals = sum(v*medians[k] for k,v in counts.items())
        yield (group,*counts.values(),totals[0]/1000,totals[1]/1000,int(totals[2]))


if __name__=='__main__':
    folder = Path(sys.argv[1])
    save(folder,'joint_projection.csv',['group','4_4','4_8','8_4','8_8',
         'estimated_prove_cli_s','estimated_verify_cli_s','estimated_bytes'],
         projected(load(folder),costs(folder)))
