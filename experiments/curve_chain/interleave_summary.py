"""Check the actual draw order and quantify uncertainty conditional on this panel."""
import json
import math
import sys
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean, median

from hybrid_summary import ORDER, layout
from interleave_schedule import ARMS, schedule
from native_summary import outer_rows
from range_replay import CASES
from range_summary import audit
from tree import log, require


def check_order(root,schedule=schedule):
    plan = (root/'schedule.txt').read_text()
    require(plan==schedule(),'schedule mismatch')
    expected = []
    for row in plan.splitlines():
        i,r,*arms = row.split()
        expected.extend((a,CASES[int(i)]+'_'+r) for a in arms)
    actual = []
    active = None
    for row in log(root/'joint.log','Window2101'):
        if row[0]=='arm':
            active = row[1]
        if row[0]=='prove':
            require(int(row[2])>0,'time')
            actual.append((active,row[1]))
    require(actual==expected,'execution order')


def interval(xs):
    xs = sorted(xs)
    return [xs[math.ceil(p*len(xs))-1] for p in (.025,.975)]


def compare(cases,mode,extra):
    rng = Random(21015)
    pairs = []
    for x in cases.values():
        base = x['full_groups_s']+x['root_s']
        test = x[mode+'_groups_s']+x['root_s']
        draws = [(base+a,test+b) for a,b in zip(x['full']['outer_s'],x[mode]['outer_s'],strict=True)]
        require(len(draws)==3,'replicates')
        pairs.append(draws)
        x[mode]['paired_savings_s'] = [a-b for a,b in draws]

    def effect(panel):
        a = median(median(t[0] for t in path) for path in panel)
        b = median(median(t[1] for t in path) for path in panel)
        return 100*(1-b/a)

    # Only four paths. Keep all arms paired and the inner calls fixed.
    exact = [effect(panel) for panel in product(pairs,repeat=4)]
    nested = [effect([rng.choices(path,k=3) for path in rng.choices(pairs,k=4)])
              for _ in range(20000)]
    diff = [mean(a-b for a,b in path) for path in pairs]
    avg = mean(diff)
    p = mean(abs(sum(s*d for s,d in zip(signs,diff)))>=abs(sum(diff))-1e-10
             for signs in product((-1,1),repeat=4))
    return dict(median_reduction_pct=effect(pairs),path_bootstrap95_pct=interval(exact),
                nested_bootstrap95_pct=interval(nested),paired_mean_saving_s=avg,
                win_draws=sum(a>b for path in pairs for a,b in path),
                win_paths_by_median=sum(x['full']['serial_s']>x[mode]['serial_s'] for x in cases.values()),
                path_sign_flip_two_sided_p=p,extra_setup_s=extra,
                first_strict_gain_windows=1 if avg>extra else (math.floor(extra/avg)+1 if avg>0 else None),
                amortized_mean_saving_s={k:avg-extra/k for k in (1,10,25,50,100)})


def summary(root):
    check_order(root)
    result = audit(root,mixed=ORDER[:4])
    result['arms']['hybrid']='4 batch + 8 bits'
    schemes = result['schemes']
    for mode,count in zip(ARMS,(0,4,12)):
        layout(outer_rows(root,mode),count,mode=='hybrid')
        v = schemes[mode]
        require(v['outer_constraints']==467400+12496*count,'shape drift')
        v['mean_serial_s'] = mean(x[mode+'_groups_s']+x['root_s']+mean(x[mode]['outer_s'])
                                  for x in result['cases'].values())
        if mode!='full':
            v['vs_full'] = compare(result['cases'],mode,v['total_setup_s']-schemes['full']['total_setup_s'])
    return result


if __name__=='__main__':
    print(json.dumps(summary(Path(sys.argv[1])),indent=2,allow_nan=False))
