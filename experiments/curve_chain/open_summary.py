"""Reconcile R1CS snapshots, matched inner calls and independently verified windows."""
import json
import sys
from pathlib import Path
from statistics import median

from hetero_summary import CAP
from native_summary import audit_outer
from open_replay import CASES
from tree import log, require


def profile(root):
    clean=log(root/'shape.log','Shape21012')
    shapes={f'{r[1]}_{r[2]}':list(map(int,r[3:])) for r in clean if r[0]=='shape'}
    result={}
    for r in log(root/'profile.log','Shape21012'):
        if r[0]=='begin':
            prev=0
            counts={}
            initial=False
        elif r[0]=='counter':
            stage,n=r[1],int(r[2])
            require(n>=prev,'counter order')
            if initial and stage!='state':
                stage='initial_opening'
            if stage=='link':
                initial=True
            if n>prev:
                counts[stage]=counts.get(stage,0)+n-prev
            prev=n
        elif r[0]=='shape':
            key=f'{r[1]}_{r[2]}'
            require(shapes[key]==list(map(int,r[3:])),'instrumentation drift')
            counts['state']+=int(r[3])-prev
            require(sum(counts.values())==int(r[3]),'constraint accounting')
            result[r[2]]=counts
    full=dict(result['full11'])
    require(full.pop('initial_opening')==62293 and full==result['root11'],'opening delta')
    return result,shapes


def audit(root):
    counts,shapes=profile(root)
    routes=log(root/'route.log','Route21011')
    require(['route','11','9','247','rejected-tail-A-B-range'] in routes,'mask')
    return paired(root,CASES,counts,shapes)


def paired(root,cases,counts,shapes,batched=False,mixed=None,spread=None):
    pair=log(root/'pair.log','Pair21012')
    sizes={r[1]:list(map(int,r[2:])) for r in pair if r[0]=='shape'}
    if batched:
        for key,label in [('full','bits'),('leaf','batch')]:
            require(sizes[key][2]==5 and [sizes[key][0],sizes[key][3]]==shapes[16][label],'capacity mismatch')
    else:
        require(sizes['full']==shapes['2222_full11'] and sizes['leaf']==shapes['2222_root11'],'shape')
    setup={r[1]:int(r[2])/1e9 for r in pair if r[0]=='setup'}
    require([r[1] for r in pair if r[0]=='alternate']==list(cases),'anchor controls')
    replay=[r.split() for r in (root/'replay.log').read_text().splitlines() if r.strip()]
    report,starts,draws={},set(),set()
    times=[]
    for k in cases:
        def rows(src,tag):
            return [r[2:] for r in src if r[:2]==[tag,k]]
        plans=[k]*3 if len(k)==4 else [k[j:j+4] for j in (0,4,8)]
        require(rows(replay,'allocation')==[[str(j)]+[p]*4 for j,p in enumerate(plans,2)],'allocation')
        trace=rows(replay,'round')
        require([r[0] for r in trace]==['2','3','4'],'rounds')
        starts.add(trace[0][2])
        require(all(a[3]==b[2] for a,b in zip(trace,trace[1:])),'handoff')
        leaves=rows(pair,'pair')
        roots=rows(pair,'root')
        require([int(r[0]) for r in leaves]==[0,1,2,3,5,6,7,8,19,20,21,22],'leaf ids')
        require([int(r[0]) for r in roots]==[4,9,23],'roots')
        require([int(r[4]) for r in leaves]==[0,1]*6,'order')
        require([r[0] for r in rows(pair,'boundary')]==['2','3','4'],'boundaries')
        radii=[]
        for j,(_,draw,_,_,radius,exact) in enumerate(trace):
            draws.add(draw)
            total=sum(int(r[3]) for r in leaves[4*j:4*j+4])+int(roots[j][2])
            require(total==int(radius) and 0<=int(exact)<=total**2<=CAP**2,'radius')
            radii.append(total)
        (budget,nll),=rows(replay,'result')
        require(sum(radii)==int(budget)<=3*CAP//2,'chain')
        calls=[(int(r[1])/1e9,int(r[2])/1e9) for r in leaves]
        times.extend(calls)
        report[k]=dict(radii=radii,heldout_nll=float(nll),root_s=sum(int(r[1]) for r in roots)/1e9,
                       full_groups_s=sum(a for a,b in calls),shared_groups_s=sum(b for a,b in calls))
        if mixed is not None:
            report[k]['hybrid_groups_s']=sum(b if i in mixed else a for i,(a,b) in enumerate(calls))
        if spread is not None:
            report[k]['spread_groups_s']=sum(b if i in spread else a for i,(a,b) in enumerate(calls))
    modes=('full','shared') if mixed is None else ('full','hybrid','shared')
    if spread is not None:
        modes=('full','hybrid','spread','shared')
    require(len(starts)==len(draws)==1,'common data')
    schemes=audit_outer(root,cases,report,{1:setup['full'],5:setup['root']},
                        modes,setup['leaf'],anchor=True,batched=batched)
    for mode,v in schemes.items():
        v['median_serial_s']=median(x[mode]['serial_s'] for x in report.values())
        v['verify_ms']=median(x[mode]['verify_ms'] for x in report.values())
        v['total_setup_s']=v['inner_setup_s']+v['outer_setup_s']
    for x in report.values():
        x['drop_pct']=100*(1-x['shared']['serial_s']/x['full']['serial_s'])
    return dict(seed=27602,modules=counts,shapes=shapes,setup_s=setup,schemes=schemes,cases=report,
                pairs=len(times),wins=sum(a>b for a,b in times),full_s=sum(a for a,b in times),
                shared_s=sum(b for a,b in times),median_paired_drop_pct=median(100*(1-b/a) for a,b in times))


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2,allow_nan=False))
