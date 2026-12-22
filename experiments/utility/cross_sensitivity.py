"""Exploratory sensitivity to the duplicate adaptive path. No primary test changes."""
from math import sqrt
from pathlib import Path
import sys
import numpy as np

from cost import save
from cross_stats import OUTCOMES,load,replay,schedule,SUMMARY

FIELDS = 'outcome baseline fft_wins gated_wins pooled_wins pooled_geo_saving min_drop_one max_drop_one'.split()


def sensitivity(data):
    summary = replay(data)
    lookup = {(row[0],row[2]):dict(zip(SUMMARY,row[2:],strict=True)) for row in summary}
    proofs = data[1]
    for e in schedule():
        modes = [[r['mode'] for r in proofs if r['policy']==policy and int(r['seed'])==e['seed']]
                 for policy in ('fft','gated')]
        if modes[0]!=modes[1]:
            raise ValueError('cannot pool different paths')
    for k in OUTCOMES:
        for base in ('dense','shared'):
            ratios = []
            for e in schedule():
                s = e['seed']
                a,b,c = [lookup[s,p][k] for p in ('fft','gated',base)]
                ratios.append([a/c,b/c,sqrt(a*b)/c])
            ratios = np.array(ratios)
            log = np.log(ratios[:,2])
            loo = -np.expm1((sum(log)-log)/(len(log)-1))
            yield k,base,*(ratios<1).sum(axis=0),-np.expm1(log.mean()),min(loo),max(loo)


if __name__=='__main__':
    folder = Path(sys.argv[1])
    save(folder,'cross_sensitivity.csv',FIELDS,sensitivity(load(folder)))
