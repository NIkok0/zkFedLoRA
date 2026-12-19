"""Audit the paired schedule, then aggregate wall time by run and transition."""
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
import sys
from analyze import save
from frontier_stats import read,BASE
from menu_chain import FIELDS,LAYERS,MODES,PRIMARY,EXTRA,select

TIMES = ('prove_ms','verify_ms','total_ms')


def schedule():
    history = read(BASE)
    for seed in (PRIMARY,EXTRA):
        seen = set()
        for n,row in enumerate(history[seed,'aware'],1):
            for j,k in enumerate(LAYERS):
                key = k.split('_')[0]+'_rank'
                last = history[seed,'aware'][n-2][key] if n>1 else 4
                shape = last,row[key]
                if seed==EXTRA:
                    if shape not in ((4,4),(5,4)) or shape in seen:
                        continue
                    seen.add(shape)
                for mode in MODES[::(-1 if (n+j)%2 else 1)]:
                    yield (seed,n,k,mode,*shape,select(mode,*shape),row['start'],row['end'])


def validate(records):
    pins = {}
    states,proofs = set(),set()
    for r,expected in zip(records,schedule(),strict=True):
        values = tuple(r[f] for f in FIELDS[:7]+FIELDS[8:10])
        if values!=tuple(map(str,expected)):
            raise ValueError(('schedule mismatch',expected))
        cap = int(r['capacity'])
        pin = r['vk_sha256']
        if pins.setdefault(cap,pin)!=pin or len(set(pins.values()))!=len(pins):
            raise ValueError('inconsistent keys')
        for h in (pin,r['round_state'],r['proof_sha256']):
            if len(h)!=64 or len(bytes.fromhex(h))!=32:
                raise ValueError('digest length')
        if r['round_state'] in states or r['proof_sha256'] in proofs:
            raise ValueError('duplicate')
        states.add(r['round_state'])
        proofs.add(r['proof_sha256'])
        p,v,t = (float(r[f]) for f in TIMES)
        if not all(isfinite(x) and x>0 for x in (p,v,t)) or t<p+v or int(r['proof_bytes'])!=164:
            raise ValueError('invalid measurements')
    if set(pins)!={4,5,6,8}:
        raise ValueError('missing capacity')


def summary(records):
    validate(records)
    panels = defaultdict(list)
    for r in records:
        key = r['input_rank']+'-'+r['output_rank']
        if r['seed']==str(PRIMARY):
            panels['primary'].append(r)
        panels[key].append(r)
    for label,rows in panels.items():
        arms = [[r for r in rows if r['mode']==m] for m in MODES]
        sums = [[sum(float(r[f]) for r in arm)/1000 for f in TIMES] for arm in arms]
        yield (label,len(arms[0]),sum(int(r['proof_bytes']) for r in arms[0]),
               *sums[0],*sums[1],1-sums[0][0]/sums[1][0],1-sums[0][2]/sums[1][2])


def load(folder):
    with (folder/'menu.csv').open() as f:
        rows = list(csv.DictReader(f))
    return rows


if __name__=='__main__':
    path = Path(sys.argv[1])
    save(path,'menu_summary.csv',['scope','pairs','bytes_per_arm',
         'adaptive_prove_s','adaptive_verify_s','adaptive_pipeline_s',
         'fixed_prove_s','fixed_verify_s','fixed_pipeline_s',
         'prove_reduction','pipeline_reduction'],summary(load(path)))
