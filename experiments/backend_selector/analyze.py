"""Validate logs and evaluate frozen policies by public shape."""
import csv
import json
import random
import sys
from pathlib import Path
from statistics import median, mean

from policy import CALIBRATION, HOLDOUT, FEATURES, MODES, fit, select, shapes

ROOT = Path(__file__).resolve().parent
FIELDS = ('width rank clients trial position sse mode v1 setup_ms constraints domain '
          'a b k z g2 solve_us prove_us verify_us bytes seed').split()
VERSION = 'zkfedlora/bn254-groth16-cost/v1'


def require(test, msg):
    if not test:
        raise ValueError(msg)


def parse(lines):
    return [dict(zip(FIELDS, line.split(',')[1:], strict=True))
            for line in lines if line.startswith('BACK,')]


def validate(rows, grid):
    index = {}
    for raw in rows:
        x = {k: raw[k] if k in ('mode','v1') else int(raw[k]) for k in FIELDS}
        d,r,n,t = (x[k] for k in ('width','rank','clients','trial'))
        key = d,r,n,t,x['mode']
        require(key not in index, key)
        index[key] = x
        require(x['position'] == (MODES.index(x['mode'])+n+t)%2, key)
        require(x['seed'] == 1000*d+100*r+n*100000+t, key)
        require(x['v1'] == ('low-rank' if (n+1)*r < d else 'dense'), key)
        require(x['bytes']==164 and x['domain']==1<<(x['constraints']-1).bit_length(), key)
        require(x['g2']==x['b'] and x['z']==x['domain']-1, key)
        require(all(x[f]>0 for f in FIELDS if f not in ('position','mode','v1')),key)
    groups = {}
    for shape in shapes(grid):
        pairs = []
        for trial in range(1,11):
            pair = [index.pop((*shape,trial,m),None) for m in MODES]
            require(all(pair) and pair[0]['sse']==pair[1]['sse'],(shape,trial))
            pairs.append(pair)
        for side in zip(*pairs):
            for f in 'setup_ms constraints domain a b k z g2'.split():
                require(len({row[f] for row in side})==1,f)
        groups[shape] = pairs
    require(not index, 'unexpected shape')
    return groups


def evaluate(groups, weights=None):
    if weights is None:
        weights = fit(groups)
    policy = {'version':VERSION, 'modes':{}}
    output = []
    for (d,r,n),pairs in groups.items():
        dense, gram = pairs[0]
        v1 = dense['v1']
        v2, prediction = select(weights,dense,gram,v1)
        policy['modes'][f'{d}x{d}-r{r}-o{r}-c{n}'] = v2
        ratios = [a['prove_us']/b['prove_us'] for a,b in pairs]
        actual = median(ratios)
        winner = 'low-rank' if actual > 1 else 'dense'
        rng = random.Random(100000*d+100*r+n)
        boot = sorted(median(rng.choices(ratios,k=10)) for _ in range(10000))
        row = dict(split='calibration' if (d,r) in CALIBRATION else 'holdout',
                   width=d,rank=r,clients=n,v1=v1,v2=v2,winner=winner,
                   predicted_ratio=round(prediction,6),observed_ratio=round(actual,6),
                   ci_low=round(boot[249],6),ci_high=round(boot[9749],6),
                   gram_wins=sum(x>1 for x in ratios))
        for i,mode in enumerate(('dense','gram')):
            row[mode+'_domain'] = pairs[0][i]['domain']
            for f in ('solve_us','prove_us','verify_us'):
                row[mode+'_'+f] = median(p[i][f] for p in pairs)
        output.append(row)
    return weights,policy,output


def metrics(groups,results):
    hold = [row for row in results if row['split']=='holdout']
    for label in ('dense','low-rank','v1','v2'):
        hits, costs, regrets = 0, [], []
        for row in hold:
            shape = row['width'],row['rank'],row['clients']
            choice = row.get(label,label)
            hits += choice==row['winner']
            side = MODES.index(choice)
            for pair in groups[shape]:
                cost = pair[side]['prove_us']
                costs.append(cost)
                regrets.append(cost/min(x['prove_us'] for x in pair)-1)
        yield dict(policy=label,shape_hits=hits,shapes=len(hold),pairs=len(costs),
                   total_s=round(sum(costs)/1e6,6),mean_pair_regret_pct=round(100*mean(regrets),4))


def savings(groups, results):
    # Resample whole paired observations, preserving both policies' costs.
    costs = []
    for row in results:
        if row['split'] != 'holdout':
            continue
        pairs = groups[row['width'],row['rank'],row['clients']]
        costs.append([(p[MODES.index(row['v1'])]['prove_us'],p[MODES.index(row['v2'])]['prove_us'])
                      for p in pairs])

    def reduction(samples):
        x,y = zip(*samples)
        return 100*(1-sum(y)/sum(x))

    point = reduction([t for group in costs for t in group])
    for method in ('fixed_shapes','resample_shapes'):
        rng = random.Random(273)
        estimates = []
        for _ in range(10000):
            draw = costs if method=='fixed_shapes' else rng.choices(costs,k=len(costs))
            estimates.append(reduction([p for group in draw for p in rng.choices(group,k=len(group))]))
        estimates.sort()
        yield dict(method=method,saved_pct=round(point,5),low_pct=round(estimates[249],5),
                   high_pct=round(estimates[9749],5))


def write(name,rows):
    with (ROOT/name).open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    if len(sys.argv)>1:
        lines = Path(sys.argv[1]).read_text().splitlines()
        require(lines.count('PASS')==5 and not any('FAIL' in s for s in lines),'failed run')
        rows = parse(lines)
    else:
        with (ROOT/'trials.csv').open() as f:
            rows = list(csv.DictReader(f))
    groups = validate(rows,{**CALIBRATION,**HOLDOUT})
    weights,policy,results = evaluate(groups)
    if len(sys.argv)>1:
        write('trials.csv',rows)
    write('shapes.csv',results)
    write('summary.csv',list(metrics(groups,results)))
    write('savings.csv',list(savings(groups,results)))
    for name,data in [('policy',policy),('coefficients',dict(zip(FEATURES,weights)))]:
        (ROOT/(name+'.json')).write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print((ROOT/'summary.csv').read_text())
