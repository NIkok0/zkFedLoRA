"""Audit the dynamic schedules from public evidence and run logs."""
import json
import sys
from pathlib import Path
from statistics import median

from dynamic_replay import CASES
from hetero_summary import CAP
from native_summary import audit_outer
from scale import seconds
from tree import log, require


def audit(root, cases=CASES, adaptive=False):
    replay = [s.split() for s in (root/'replay.log').read_text().splitlines() if s.strip()]
    inner = log(root/'inner.log', 'HeteroInner2105')
    group = log(root/'budget.log', 'Budget2107')
    setup = {int(s[1]):seconds(s[2]) for s in inner if s[0]=='setup'}
    cost, = [int(s[1])/1e9 for s in group if s[0]=='setup']
    size, = [list(map(int,s[1:])) for s in group if s[0]=='shape']
    require(size==[458115,4498,5], 'shared shape')
    require([s[1:] for s in group if s[0]=='rejected']==
            [[k,'wrong-total','same-total'] for k in cases], 'negative controls')
    ids = [0,1,2,3,5,6,7,8,19,20,21,22]
    prefixes, draws, report = {}, set(), {}
    for k in cases:
        def entries(rows, name):
            return [s[2:] for s in rows if s[:2]==[name,k]]
        if adaptive:
            policies = [p for row in entries(replay,'allocation') for p in row[1:]]
            require(len(policies)==12,'adaptive schedule')
        else:
            policies = [k[i:i+4] for i in (0,4,8)]
            require(entries(replay,'allocation')==[[str(i),p] for i,p in enumerate(policies,2)],'schedule')
        path = ''.join(policies)
        step = 16 if adaptive else 4
        nodes = sorted((int(i),int(t)/1e9,int(r)) for i,t,r in entries(inner,'verified'))
        require([i for i,_,_ in nodes]==list(range(10))+list(range(19,24)), 'reference')
        radii = [sum(r for _,_,r in nodes[i:i+5]) for i in (0,5,10)]
        trace = entries(replay,'round')
        require([int(s[0]) for s in trace]==[2,3,4], 'rounds')
        require(all(a[3]==b[2] for a,b in zip(trace,trace[1:])), 'handoff')
        for j,(_,draw,before,after,r,exact) in enumerate(trace):
            draws.add(draw)
            require(int(r)==radii[j] and 0<=int(exact)<=int(r)**2<=CAP**2,'radius')
            for prefix,state in [(path[:step*j],before),(path[:step*(j+1)],after)]:
                require(prefixes.setdefault(prefix,state)==state, 'shared prefix')
        (total,nll), = entries(replay,'result')
        require(int(total)==sum(radii)<=3*CAP//2, 'window')
        tags = [sum('2458'.index(ch)<<(2*i) for i,ch in enumerate(p)) for p in policies]
        require(entries(group,'tag')==[[str(i),str(tags[j if adaptive else j//4])] for j,i in enumerate(ids)],'tags')
        pairs = entries(group,'paired')
        require([int(i) for i,_ in pairs]==ids,'paired public inputs')
        boundary = entries(group,'boundary')
        require([int(i) for i,_ in boundary]==[2,3,4] and all(int(r)>0 for _,r in boundary),'boundary')
        report[k] = dict(policies=policies, radii=radii, heldout_nll=float(nll),
                         root_s=sum(t for i,t,_ in nodes if i not in ids),
                         shared_groups_s=sum(int(t) for _,t in pairs)/1e9)
    require(len(draws)==1,'draws')
    scheme = audit_outer(root,cases,report,setup,('shared',),cost)['shared']
    scheme.update(group_setup_s=cost,root_setup_s=setup[5],group_constraints=size[0],
                  total_setup_s=scheme['inner_setup_s']+scheme['outer_setup_s'],
                  median_serial_s=median(v['shared']['serial_s'] for v in report.values()),
                  median_verify_ms=median(v['shared']['verify_ms'] for v in report.values()))
    return dict(seed=27602,scheme=scheme,cases=report)


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2,allow_nan=False))
