"""Evaluate the predictions archived BEFORE the two prospective runs."""
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median
import sys

from cost import (BASE,CFG,FUTURE,METRICS,MODELS,MODES,PLAN,pairs,records,save,
                  score,structure)
from holdout import RAW

KEY = 'width rank clients mode a b k z committed'.split()
DETAIL = ('width rank clients dense_ms shared_ms dense_wins shared_wins '
          'dense_first_wins dense_second_wins min_loo_delta max_loo_delta').split()


def frozen():
    for path,digest in [
        (PLAN,'b625db2d64787950b3b8c3b373b9327c096c40e57d8a95f61cbd003ef17af881'),
        (BASE/'cost_features.csv','3f01705be17d06abb979685d767c3466a010e399e7560d9de075e5b664ecdb1e'),
        (BASE/'cost_predictions.csv','b41ba735f5672d09904a386dd660211c1a6816b22004b0b50f802ac648d5735b')]:
        if sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'changed frozen input {path}')
    rows = records(BASE/'cost_predictions.csv')
    pred = []
    for (s,name),r in zip(((s,name) for s in FUTURE for name in MODELS),rows,strict=True):
        if tuple(map(int,list(r.values())[:3]))!=s or r['model']!=name:
            raise ValueError('unexpected forecast')
        pred.append((*s,name,float(r['dense_ms']),float(r['shared_ms']),r['choice']))
    return structure(records(BASE/'cost_features.csv')),pred


def evaluate(rows,keys):
    table,pred = frozen()
    details,labels = measured(rows,keys,table,FUTURE,CFG['paired_trials'])
    return details,list(score(table,labels,FUTURE,pred))


def measured(rows,keys,table,shapes,n):
    for (s,m),r in zip(pairs(shapes),keys,strict=True):
        if (list(r)!=KEY or tuple(int(r[k]) for k in KEY[:3])!=s or r['mode']!=m or
            any(int(r[k])!=table[s,m][k] for k in KEY[4:])):
            raise ValueError('actual MSM sizes differ from structural counts')
    expected = ((s,j,MODES[(j+i)%2]) for s in shapes for j in range(n+1) for i in range(2))
    times = {key:[] for key in pairs(shapes)}
    for (s,j,m),r in zip(expected,rows,strict=True):
        if (list(r)!=RAW or tuple(int(r[k]) for k in RAW[:3])!=s or r['mode']!=m or
            int(r['trial'])!=j or int(r['proof_bytes'])!=196 or
            any(int(r[k])!=table[s,m][k] for k in ('domain','constraints')) or
            not all(0<float(r[k]) and isfinite(float(r[k])) for k in ('prove_ms','verify_ms'))):
            raise ValueError('invalid prospective record')
        if j:
            times[s,m].append(float(r['prove_ms']))
    details = []
    for s in shapes:
        d,g = (times[s,m] for m in MODES)
        wins = [x<y for x,y in zip(d,g,strict=True)]
        delta = [median(g[:i]+g[i+1:])/median(d[:i]+d[i+1:])-1 for i in range(n)]
        details.append((*s,median(d),median(g),sum(wins),sum(x>y for x,y in zip(d,g)),
                        sum(wins[1::2]),sum(wins[::2]),min(delta),max(delta)))
    labels = {key:median(t) for key,t in times.items()}
    return details,labels


def load_run(folder,plan,shapes):
    if (folder/'protocol.json').read_bytes()!=plan.read_bytes():
        raise ValueError('protocol mismatch')
    rows = [r for s in shapes for r in records(folder/('scale_%d_%d_%d.csv'%s))]
    keys = []
    for s,m in pairs(shapes):
        key, = records(folder/('key_%d_%d_%d_%s.csv'%(*s,m)))
        keys.append(dict(zip(KEY[:4],(*s,m)),**key))
    return rows,keys


if __name__=='__main__':
    folder = Path(sys.argv[1])
    rows,keys = load_run(folder,PLAN,FUTURE)
    details,metrics = evaluate(rows,keys)
    save(folder,'cost_raw.csv',RAW,(r.values() for r in rows))
    save(folder,'cost_keys.csv',KEY,(r.values() for r in keys))
    save(folder,'cost_observed.csv',DETAIL,details)
    save(folder,'cost_prospective.csv',METRICS,metrics)
