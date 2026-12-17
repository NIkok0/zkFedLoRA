"""Reconcile three initialization seeds and the primary recursive proof run."""
import json
import math
import random
import sys
from pathlib import Path
from statistics import mean

from adaptive_replay import CASES, OPTIONS
from dynamic_summary import audit as audit_chain
from hetero_summary import CAP
from tree import require


def training(path,seed,cases=CASES):
    rows = [s.split() for s in path.read_text().splitlines() if s.strip()]
    result,draws,starts = {},set(),set()
    for case in cases:
        def records(label):
            return [r[2:] for r in rows if r[:2]==[label,case]]
        trace,plans,times = map(records,('round','allocation','selection_s'))
        for data in (trace,plans,times):
            require([r[0] for r in data]==['2','3','4'],'round indices')
        starts.add(trace[0][2])
        require(all(a[3]==b[2] for a,b in zip(trace,trace[1:])),'handoff')
        for n,draw,_,_,r,exact in trace:
            draws.add(draw)
            require(0<=int(exact)<=int(r)**2<=CAP**2,'radius')
        for n,*slots in plans:
            require(len(slots)==4 and all(tuple(map(int,p)) in OPTIONS for p in slots),'budget')
            if case in ('fixed','balanced'):
                require(slots==[('2458' if case=='fixed' else '4555')]*4,'fixed')
            elif case=='random':
                rng=random.Random(seed*100+int(n))
                require(slots==[''.join(map(str,rng.choice(OPTIONS))) for _ in range(4)],'random')
        (total,nll),=records('result')
        require(math.isfinite(float(nll)) and int(total)==sum(int(s[4]) for s in trace)<=3*CAP//2,'result')
        result[case]=dict(nll=float(nll),selection_s=sum(float(t) for _,t in times),
                          schedules=[row[1:] for row in plans],radius=int(total))
    require(len(starts)==len(draws)==1,'matched training')
    return result,starts.pop(),draws.pop()


def audit(root):
    results,starts,draws={},{},set()
    for seed in (27602,27603,27604):
        folder = root if seed==27602 else root/str(seed)
        results[seed],starts[seed],draw=training(folder/'replay.log',seed)
        draws.add(draw)
    require(len(draws)==1 and len(set(starts.values()))==3,'seed control')
    chain=audit_chain(root,CASES,adaptive=True)
    stats={}
    for case in CASES:
        nll=[v[case]['nll'] for v in results.values()]
        delta=[v[case]['nll']-v['fixed']['nll'] for v in results.values()]
        stats[case]=dict(mean_nll=mean(nll),delta_vs_fixed=delta,mean_delta=mean(delta),
                         wins_vs_fixed=sum(x<0 for x in delta))
        stats[case]['paired_deltas'] = {}
        for baseline in ('balanced','random'):
            diffs=[v[case]['nll']-v[baseline]['nll'] for v in results.values()]
            stats[case]['paired_deltas'][baseline]=dict(mean_delta=mean(diffs),wins=sum(x<0 for x in diffs))
    return dict(training=results,comparison=stats,proof=chain)


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2,allow_nan=False))
