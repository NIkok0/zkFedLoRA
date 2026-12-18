"""Validate the fixed cost model and matched four-arm schedule."""
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from hybrid_summary import ORDER
from interleave_summary import check_order,compare
from native_summary import outer_rows
from range_replay import CASES
from range_summary import audit
from route_schedule import ARMS,schedule
from tree import log,require


def summary(root):
    check_order(root,schedule)
    orders=[row.split()[2:] for row in schedule().splitlines()]
    for col in zip(*orders):
        require(Counter(col)==Counter({a:3 for a in ARMS}),'position')
    require(Counter(pair for row in orders for pair in zip(row,row[1:]))==
            Counter({(a,b):3 for a in ARMS for b in ARMS if a!=b}),'adjacency')
    require([r[1] for r in log(root/'pair.log','Pair21012') if r[0]=='alternate-bit']==list(CASES),'bit anchors')
    slots=dict(full=(),hybrid=range(8),spread=ORDER[:8],shared=range(12))
    res=audit(root,mixed=slots['hybrid'],spread=slots['spread'])
    res['arms'].update(hybrid='packed 4/4/0',spread='spread 3/3/2')
    cases=res['cases']
    schemes=res['schemes']
    for mode,indices in slots.items():
        rows=outer_rows(root,mode)
        for tag in ['batch-count','shared-msm']:
            require([int(r[1]) for r in rows if r[0]==tag]==[len(indices)],tag)
        require([tuple(map(int,r[1:])) for r in rows if r[0]=='batch-slot']==
                sorted(divmod(j,4) for j in indices),'schedule')
        counts=[sum(j//4==r for j in indices) for r in range(3)]
        predicted=417423+11740*len(indices)+2145*sum(0<c<4 for c in counts)
        v=schemes[mode]
        require(v['outer_constraints']==predicted,'model drift')
        v['batch_per_round']=counts
        v['predicted_constraints']=predicted
        v['mean_serial_s']=mean(x[mode+'_groups_s']+x['root_s']+mean(x[mode]['outer_s']) for x in cases.values())
        require(all(x[mode]['proof_B']==388 for x in cases.values()),'size')
        if mode!='full':
            v['vs_full']=compare(cases,mode,v['total_setup_s']-schemes['full']['total_setup_s'])
    # Use a fresh view so the original paired savings remain relative to bits.
    view={k:dict(full=x['spread'],full_groups_s=x['spread_groups_s'],root_s=x['root_s'],
                 hybrid=dict(x['hybrid']),hybrid_groups_s=x['hybrid_groups_s']) for k,x in cases.items()}
    res['packed_vs_spread']=compare(view,'hybrid',schemes['hybrid']['total_setup_s']-schemes['spread']['total_setup_s'])
    return res


if __name__=='__main__':
    print(json.dumps(summary(Path(sys.argv[1])),indent=2,allow_nan=False))
