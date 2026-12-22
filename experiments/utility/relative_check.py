"""Replay fixed decisions. No regression is refitted when reading prospective data."""
from hashlib import sha256
from math import exp
from pathlib import Path
import sys

from cost_check import DETAIL,KEY,RAW,load_run,measured
from relative import (BASE,CFG,METRICS,NEW,PLAN,PRED,metrics,records,save,
                      structure,target)

REPORT = [*DETAIL,'pred_ratio','actual_ratio','abs_log_error','use_model','gated','regret']


def locked():
    features = BASE/'relative_features.csv'
    decisions = BASE/'relative_predictions.csv'
    for path,digest in (
        (PLAN,'659c52d1cdce518a2a1c46f5a5b524e9e5e0064b784e9c6da591d4db18e67660'),
        (features,'fa55520627318ae17a6c7fb49fcafcb2b0839ed50eb952f7f555e00b8996e8a5'),
        (decisions,'c722e8a2491934dd8aea430125545db8cff8ea6772ea8ca355d66944ba3a82eb')):
        if sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'changed frozen input {path}')
    pred = []
    for s,r in zip(NEW,records(decisions),strict=True):
        if list(r)!=PRED or tuple(int(r[k]) for k in PRED[:3])!=s:
            raise ValueError('forecast order')
        pred.append((*s,*(float(r[k]) for k in PRED[3:5]),int(r['stable']),int(r['use_model']),
                     *(r[k] for k in PRED[7:])))
    return structure(records(features),NEW),pred


def evaluate(rows,keys):
    table,pred = locked()
    details,labels = measured(rows,keys,table,NEW,CFG['paired_trials'])
    report = []
    for s,detail,r in zip(NEW,details,pred,strict=True):
        actual = target(labels,s)
        regret = labels[s,r[-1]]/min(detail[3:5])-1
        report.append((*detail,exp(r[3]),exp(actual),abs(r[3]-actual),r[6],r[-1],regret))
    return report,list(metrics(pred,labels))


if __name__=='__main__':
    folder = Path(sys.argv[1])
    rows,keys = load_run(folder,PLAN,NEW)
    details,scores = evaluate(rows,keys)
    save(folder,'relative_raw.csv',RAW,(r.values() for r in rows))
    save(folder,'relative_keys.csv',KEY,(r.values() for r in keys))
    save(folder,'relative_observed.csv',REPORT,details)
    save(folder,'relative_prospective.csv',METRICS,scores)
