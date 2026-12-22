"""P3.2.18 public R1CS cost model. No timing or witness inputs at inference."""
import json
from pathlib import Path
from statistics import median
import sys
import numpy as np

from activation_stats import BASE,records
from analyze import save
from holdout import MEASURED,SHAPES,MODES,protocol,validate
from joint_scale import dispatch,summary

PLAN = Path(__file__).with_name('forecast.json')
CFG = json.loads(PLAN.read_bytes())
TRAIN = MEASURED+SHAPES+protocol('disagreement')[1]
FUTURE = tuple(map(tuple,CFG['shapes']))
ALL = TRAIN+FUTURE
FIELDS = ('width rank clients mode constraints domain wires a b k z committed '
          'nnz_l nnz_r nnz_o wide_rows max_row').split()
FEATURES = 'log_fft utilization g1_per_row g2_per_row log_nnz_per_row wide_fraction'.split()
MODELS = {'fft_util':[0,1], 'no_msm':[0,1,4,5], 'no_sparse':[0,1,2,3],
          'no_util':[0,2,3,4,5], 'full':list(range(6))}
PRED = 'width rank clients model dense_ms shared_ms choice'.split()


def pairs(shapes):
    return [(s,m) for s in shapes for m in MODES]


def structure(rows, shapes=ALL):
    if len(set(shapes))!=len(shapes):
        raise ValueError('overlap')
    table = {}
    for (s,m),r in zip(pairs(shapes),rows,strict=True):
        if list(r)!=FIELDS or tuple(int(r[k]) for k in FIELDS[:3])!=s or r['mode']!=m:
            raise ValueError('bad structural panel')
        v = {k:int(r[k]) for k in FIELDS[4:]}
        c,d,w = v['constraints'],v['domain'],v['wires']
        if (min(v.values())<=0 or d!=1<<(c-1).bit_length() or v['z']!=d-1 or
            max(v['a'],v['b'],v['k']+v['committed'])>w or v['wide_rows']>c):
            raise ValueError('invalid dimensions')
        table[s,m] = v
    return table


def inputs(v):
    c,d = v['constraints'],v['domain']
    g1 = v['a']+v['b']+v['k']+v['z']+2*v['committed']
    terms = v['nnz_l']+v['nnz_r']+v['nnz_o']
    return [np.log(d*np.log2(d)),c/d,g1/c,v['b']/c,np.log(terms/c),v['wide_rows']/c]


def history(table):
    labels = {}
    for row in summary(records(BASE/'joint_scale.csv')):
        if row[3] in MODES:
            labels[row[:3],row[3]] = row[4:7]
    for study in ('holdout','disagreement'):
        for s,panel in validate(records(BASE/f'{study}_raw.csv'),study).items():
            for m,a in panel.items():
                labels[s,m] = (*a[0][:2],median(r[2] for r in a[1:]))
    if set(labels)!=set(pairs(TRAIN)):
        raise ValueError('incomplete training set')
    for key,(c,d,_) in labels.items():
        if (c,d)!=(table[key]['constraints'],table[key]['domain']):
            raise ValueError(f'circuit mismatch {key}')
    return {key:r[2] for key,r in labels.items()}


def fit(table,labels,train,model):
    # Standardization is local to each training fold. Intercept is not penalized.
    cols = MODELS[model]
    x = np.array([inputs(table[k]) for k in pairs(train)])[:,cols]
    y = np.log([labels[k] for k in pairs(train)])
    scale = x.std(axis=0)
    z = (x-x.mean(axis=0))/np.where(scale>1e-12,scale,1.)
    beta = np.linalg.solve(z.T@z+CFG['ridge']*np.eye(len(cols)),z.T@(y-y.mean()))
    weights = np.zeros(len(FEATURES))
    weights[cols] = beta/np.where(scale>1e-12,scale,1.)
    return np.r_[y.mean()-weights[cols]@x.mean(axis=0),weights]


def infer(table,s,weights):
    return [float(np.exp(np.r_[1.,inputs(table[s,m])]@weights)) for m in MODES]


def forecast(table,labels,shapes):
    for s in shapes:
        train = tuple(t for t in TRAIN if t!=s)
        for model in MODELS:
            d,g = infer(table,s,fit(table,labels,train,model))
            yield (*s,model,round(d,6),round(g,6),'dense' if d<g else 'shared')


def score(table,labels,shapes,rows):
    predictions = {(r[:3],r[3]):r[4:] for r in rows}
    for model in ['arithmetic','fft',*MODELS]:
        errors,regrets = [],[]
        for s in shapes:
            if model=='arithmetic':
                choice = dispatch(*s)
            elif model=='fft':
                choice = 'dense' if table[s,'dense']['domain']<table[s,'shared']['domain'] else 'shared'
            else:
                d,g,choice = predictions[s,model]
                errors.extend(abs(p/labels[s,m]-1) for p,m in zip((d,g),MODES))
            regrets.append(labels[s,choice]/min(labels[s,m] for m in MODES)-1)
        avg,worst = float(np.mean(regrets)),max(regrets)
        yield (model,len(shapes),regrets.count(0),avg,worst,float(np.mean(errors)) if errors else '',
               int(avg<CFG['strict_mean_limit'] and worst<CFG['strict_max_limit']))


METRICS = 'model shapes wins mean_regret max_regret mape passes'.split()


def build(folder):
    rows = [r for s in ALL for r in records(folder/('cost_%d_%d_%d.csv'%s))]
    table = structure(rows)
    labels = history(table)
    save(folder,'cost_features.csv',FIELDS,([r[k] for k in FIELDS] for r in rows))
    cv = list(forecast(table,labels,TRAIN))
    save(folder,'cost_cv.csv',PRED,cv)
    save(folder,'cost_metrics.csv',METRICS,score(table,labels,TRAIN,cv))
    save(folder,'cost_predictions.csv',PRED,forecast(table,labels,FUTURE))
    save(folder,'cost_weights.csv',['intercept',*FEATURES],[fit(table,labels,TRAIN,'full')])


if __name__=='__main__':
    build(Path(sys.argv[1]))
