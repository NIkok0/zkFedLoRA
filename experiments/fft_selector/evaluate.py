"""Score frozen rules by replay, resampling whole shapes and paired trials."""
import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

import numpy as np

from model import (FEATURES, MODES, TEST, VERSION, decide, fit, history,
                   parse, require, validate)


def write_csv(path,rows):
    with path.open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(root):
    rows=[]
    for d,r in TEST:
        lines=(root/f'{d}-{r}.log').read_text().splitlines()
        require(any(s.startswith('--- PASS: TestFFTSelector298 ') for s in lines),(d,r))
        batch=parse(lines)
        require(all((int(row['width']),int(row['rank']))==(d,r) for row in batch),'wrong binary')
        rows.extend(batch)
    return validate(rows,TEST)


def bootstrap(base,other):
    rng=np.random.default_rng(298)
    s,n=base.shape
    groups=rng.integers(s,size=(10000,s,1))
    trials=rng.integers(n,size=(10000,s,n))
    def sums(x):
        return x[groups,trials].sum(axis=(1,2))
    savings=100*(1-sums(other)/sums(base))
    return np.percentile(savings,[2.5,97.5]).tolist()


def compare(groups,weights):
    decisions=[]
    costs={}
    export={'version':VERSION,'modes':{}}
    for (d,r,n),pairs in groups.items():
        picks,ratios=decide(*pairs[0],weights)
        a,b=pairs[0]
        times=np.asarray([[x['prove_us'] for x in pair] for pair in pairs])
        observed=median(times[:,0]/times[:,1])
        actual=int(observed>1)
        result=dict(width=d,rank=r,clients=n,dense_n=a['constraints'],gram_n=b['constraints'],
                    dense_fft=a['domain'],gram_fft=b['domain'],
                    dense_us=median(times[:,0]),gram_us=median(times[:,1]),
                    observed_ratio=observed, winner=MODES[actual],
                    **{label+'_ratio':v for label,v in ratios.items()})
        for label,pick in picks.items():
            costs.setdefault(label,[]).append(times[:,pick])
            result[label]=MODES[pick]
        decisions.append(result)
        export['modes'][f'{d}x{d}-r{r}-o{r}-c{n}']=result['fft_backend']
    costs={label:np.array(v) for label,v in costs.items()}
    baseline=costs['min_constraints']
    summary=[]
    for label,us in costs.items():
        low,high=bootstrap(baseline,us)
        summary.append(dict(policy=label,gram=sum(s[label]==MODES[1] for s in decisions),
            hits=sum(s[label]==s['winner'] for s in decisions),seconds=us.sum()/1e6,
            saved_vs_min_pct=100*(1-us.sum()/baseline.sum()),low_pct=low,high_pct=high))
    # Isolate the incremental result of fitting with the FFT feature.
    low,high=bootstrap(costs['no_fft'],costs['fft_backend'])
    ablation=dict(saved_vs_no_fft_pct=100*(1-costs['fft_backend'].sum()/costs['no_fft'].sum()),
                  low_pct=low, high_pct=high,
                  changed=sum(r['no_fft']!=r['fft_backend'] for r in decisions))
    diagnostics=[]
    for subset in ('all','same','cross'):
        mask=np.array([subset=='all' or (s['dense_fft']==s['gram_fft'])==(subset=='same')
                       for s in decisions])
        if not mask.any():
            continue
        for label in weights:
            errors=[abs(math.log(s[label+'_ratio']/s['observed_ratio']))
                    for s,ok in zip(decisions,mask) if ok]
            diagnostics.append(dict(panel=subset,model=label,shapes=int(mask.sum()),
                mean_abs_log_error=sum(errors)/len(errors),
                disagreements_vs_min=sum(ok and s[label]!=s['min_constraints']
                                         for s,ok in zip(decisions,mask.tolist())),
                saved_vs_min_pct=100*(1-costs[label][mask].sum()/baseline[mask].sum())))
    return decisions,summary,diagnostics,export,ablation


def main(root):
    train=history()
    weights={'no_fft':fit(train,False),'fft_backend':fit(train)}
    groups=load(root)
    require(not train.keys() & groups.keys(),'shape overlap')
    decisions,summary,diagnostics,export,ablation=compare(groups,weights)
    write_csv(root/'trials.csv',[x for pairs in groups.values() for pair in pairs for x in pair])
    write_csv(root/'decisions.csv',decisions)
    write_csv(root/'summary.csv',summary)
    write_csv(root/'diagnostics.csv',diagnostics)
    coefficients={k:dict(zip(FEATURES,v,strict=True)) for k,v in weights.items()}
    for name,obj in [('coefficients',coefficients),('policy',export),('ablation',ablation)]:
        (root/(name+'.json')).write_text(json.dumps(obj,indent=2)+'\n')
    for row in summary:
        print(row)


if __name__=='__main__':
    main(Path(sys.argv[1]))
