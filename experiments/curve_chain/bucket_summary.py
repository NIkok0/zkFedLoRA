"""Audit a three-key per-round menu and a padded recursive control."""
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median

from bucket_replay import CASES
from hetero_summary import CAP
from native_summary import audit_outer
from scale import seconds
from tree import log, require


def capacity(total):
    return 16 if total<=16 else 24 if total<=24 else 32


def audit(root):
    replay=[s.split() for s in (root/'replay.log').read_text().splitlines() if s.strip()]
    base=log(root/'inner.log','HeteroInner2105')
    compact=log(root/'bucket.log','Bucket21011')
    route=log(root/'route.log','Route21011')
    counts=Counter(capacity(sum(x)) for x in product((2,4,5,8),repeat=4))
    require([r[1:] for r in route if r[0]=='route']==[
        [str(c),str(counts[c]),str(256-counts[c]),'rejected-tail-A-B-range']
        for c in (16,24)],'routing')
    sizes={int(r[1]):int(r[2]) for r in compact if r[0]=='shape'}
    reference,=[r for r in compact if r[0]=='reference']
    sizes[32]=int(reference[1])
    require(set(sizes)=={16,24,32} and sizes[32]==int(next(r[3] for r in base if r[:2]==['shape','1'])),'sizes')
    setup={int(r[1]):seconds(r[2]) for r in base if r[0]=='setup'}
    # Use the isolated setup of the recompiled reference for both modes.
    setup[1]=int(reference[2])/1e9
    costs={int(r[1]):int(r[2])/1e9 for r in compact if r[0]=='setup'}
    require(set(costs)=={16,24},'group keys')
    pairs=[r for r in compact if r[0]=='paired']
    require(all(int(r[6])==j%2 for j,r in enumerate(pairs)),'order')
    expected,edges,report,draws,starts=[],[],{},set(),set()
    ids=[*range(10),*range(19,24)]
    for k in CASES:
        def rows(data,label):
            return [r[2:] for r in data if r[:2]==[label,k]]
        policies=[k]*3 if len(k)==4 else [k[i:i+4] for i in (0,4,8)]
        require(rows(replay,'allocation')==[[str(j)]+[p]*4 for j,p in enumerate(policies,2)],'allocation')
        totals=[sum(map(int,p)) for p in policies]
        caps=list(map(capacity,totals))
        nodes=sorted((int(i),int(t)/1e9,int(r)) for i,t,r in rows(base,'verified'))
        require([i for i,_,_ in nodes]==ids,'nodes')
        trace=rows(replay,'round')
        require([r[0] for r in trace]==['2','3','4'],'rounds')
        starts.add(trace[0][2])
        require(all(a[3]==b[2] for a,b in zip(trace,trace[1:])),'handoff')
        radii=[sum(r for _,_,r in nodes[j:j+5]) for j in (0,5,10)]
        for j,(_,draw,_,_,r,exact) in enumerate(trace):
            draws.add(draw)
            require(int(r)==radii[j] and 0<=int(exact)<=int(r)**2<=CAP**2,'radius')
            if caps[j]!=32:
                edges.append((k,j+2))
                expected.extend((k,i,caps[j]) for i in ids[5*j:5*j+4])
        (total,nll),=rows(replay,'result')
        require(int(total)==sum(radii)<=3*CAP//2,'window')
        common=sum(t for j,(_,t,_) in enumerate(nodes) if j%5!=4 and caps[j//5]==32)
        paired=rows(compact,'paired')
        old=common+sum(int(p[3])/1e9 for p in paired)
        new=common+sum(int(p[2])/1e9 for p in paired)
        report[k]=dict(totals=totals,capacities=caps,radii=radii,heldout_nll=float(nll),
                       root_s=sum(t for j,(_,t,_) in enumerate(nodes) if j%5==4),
                       padded_groups_s=old,bucket_groups_s=new,group_drop_pct=100*(1-new/old))
    require(len(draws)==len(starts)==1,'matching')
    require(sorted(expected)==sorted((r[1],int(r[2]),int(r[3])) for r in pairs),'pair coverage')
    require(sorted(edges)==sorted((r[1],int(r[2])) for r in compact if r[0]=='boundary' and int(r[3])>0),'boundary coverage')
    schemes=audit_outer(root,CASES,report,setup,('padded','bucket'),setup[1]+sum(costs.values()))
    for mode,v in schemes.items():
        v['total_setup_s']=v['inner_setup_s']+v['outer_setup_s']
        v['median_serial_s']=median(x[mode]['serial_s'] for x in report.values())
        v['median_verify_ms']=median(x[mode]['verify_ms'] for x in report.values())
    for x in report.values():
        x['serial_drop_pct']=100*(1-x['bucket']['serial_s']/x['padded']['serial_s'])
    return dict(seed=27602,coverage=counts,group_constraints=sizes,group_setup_s={**costs,32:setup[1]},
                paired=len(pairs),boundaries=len(edges),schemes=schemes,cases=report)


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2,allow_nan=False))
