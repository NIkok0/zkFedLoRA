"""P3.2.19: paired log-time prediction with nested calibration and FFT fallback."""
import json
from pathlib import Path
import sys
import numpy as np

from cost import (ALL,BASE,FIELDS,FUTURE,MODES,dispatch,fit,history,infer,inputs,
                  records,save,structure)
from cost_check import frozen,measured

PLAN = Path(__file__).with_name('relative.json')
CFG = json.loads(PLAN.read_bytes())
NEW = tuple(map(tuple,CFG['shapes']))
POLICIES = ('arithmetic','fft','absolute','relative','gated')
PRED = ['width','rank','clients','log_ratio','error_cutoff','stable','use_model',*POLICIES]
METRICS = 'policy shapes wins mean_regret max_regret fft_overrides passes'.split()


def training():
    table,_ = frozen()
    labels = history(table)
    _,extra = measured(records(BASE/'cost_raw.csv'),records(BASE/'cost_keys.csv'),table,FUTURE,6)
    labels.update(extra)
    if set(ALL)&set(NEW):
        raise ValueError('previously timed shape')
    return table,labels


def features(table,s):
    d,g = [np.asarray(inputs(table[s,m])) for m in MODES]
    return d-g


def target(labels,s):
    return np.log(labels[s,'dense']/labels[s,'shared'])


def weights(table,labels,train):
    x = np.stack([features(table,s) for s in train])
    y = np.array([target(labels,s) for s in train])
    scale = x.std(axis=0)
    scale[scale<1e-12] = 1.
    z = (x-x.mean(axis=0))/scale
    beta = np.linalg.solve(z.T@z+CFG['ridge']*np.eye(x.shape[1]),z.T@(y-y.mean()))/scale
    return np.r_[y.mean()-beta@x.mean(axis=0),beta]


def calibrate(table,labels,train):
    # Each inner residual is out-of-fold and excludes the outer test shape.
    sub = np.stack([weights(table,labels,[t for t in train if t!=s]) for s in train])
    errors = [abs(np.r_[1.,features(table,s)]@b-target(labels,s)) for s,b in zip(train,sub)]
    cutoff = np.quantile(errors,CFG['error_quantile'],method='higher')
    return weights(table,labels,train),sub,cutoff


def predict(table,labels,s):
    train = tuple(t for t in ALL if t!=s)
    beta,sub,cutoff = calibrate(table,labels,train)
    x = np.r_[1.,features(table,s)]
    delta = float(x@beta)
    stable = bool(np.all((sub@x)*delta>0))
    use = stable and abs(delta)>cutoff
    fft = 'dense' if table[s,'dense']['domain']<table[s,'shared']['domain'] else 'shared'
    relative = 'dense' if delta<0 else 'shared'
    d,g = infer(table,s,fit(table,labels,train,'full'))
    return (*s,delta,float(cutoff),int(stable),int(use),dispatch(*s),fft,
            'dense' if d<g else 'shared',relative,relative if use else fft)


def metrics(pred,labels):
    for policy in POLICIES:
        regrets = []
        changed = 0
        for row in pred:
            s = row[:3]
            choice = row[PRED.index(policy)]
            changed += int(choice!=row[PRED.index('fft')])
            regrets.append(labels[s,choice]/min(labels[s,m] for m in MODES)-1)
        avg,worst = float(np.mean(regrets)),max(regrets)
        yield (policy,len(pred),regrets.count(0),avg,worst,changed,
               int(avg<CFG['strict_mean_limit'] and worst<CFG['strict_max_limit']))


def build(folder):
    table,labels = training()
    rows = [r for s in NEW for r in records(folder/('cost_%d_%d_%d.csv'%s))]
    table.update(structure(rows,NEW))
    save(folder,'relative_features.csv',FIELDS,([r[k] for k in FIELDS] for r in rows))
    cv = [predict(table,labels,s) for s in ALL]
    save(folder,'relative_cv.csv',PRED,cv)
    save(folder,'relative_metrics.csv',METRICS,metrics(cv,labels))
    save(folder,'relative_predictions.csv',PRED,[predict(table,labels,s) for s in NEW])


if __name__=='__main__':
    build(Path(sys.argv[1]))
