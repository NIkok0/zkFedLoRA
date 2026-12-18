"""Audit compilation axes separately from measured five-seed proof timings."""
import hashlib
import json
from pathlib import Path
from statistics import median
from itertools import product
import sys

from generalize_replay import CASES,SEEDS
from hetero_summary import CAP
from hybrid_summary import ORDER,layout
from tree import log,require


def compile_audit(root):
    core=log(root/'core.log','Core21019')
    rows=[list(map(int,r[1:])) for r in core if r[0]=='core']
    expected={(4,w,r) for w in (64,128,256) for r in (2,4,8,16)} | {(n,64,2) for n in (8,16,32,64)}
    require(len(rows)==16 and {tuple(r[:3]) for r in rows}==expected,'core grid')
    require(all(p==2 and fft==1<<(n+p-1).bit_length() for _,_,_,n,p,fft in rows),'core fft')
    log(root/'pair.log','Pair21012')
    windows=log(root/'span.log','Span21019')
    counts={(s[1],s[2]):int(s[3]) for s in windows if s[0]=='span'}
    require(len(counts)==24 and sum(s[:3]==['---','PASS:','TestSpan21019'] for s in windows)==24,'windows')
    slopes={}
    for share in ('true','false'):
        slope=counts['000',share]-counts['00',share]
        slopes[share]=slope
        for length in (1,2,3,4,6):
            require(('0'*length,share) in counts,'missing span')
    spans=[]
    for r in windows:
        if r[0]!='span':
            continue
        _,pattern,share,n,p,fft=r
        t=len(pattern)
        b=sum(map(int,pattern))
        m=sum(s not in '04' for s in pattern)
        predicted=slopes[share]*t+3+33*(t>1)+11740*b+2145*m*(share=='true')
        require(int(p)==7 and int(fft)==1<<(int(n)+6).bit_length(),'outer fft')
        spans.append(dict(layout=pattern,shared=share=='true',constraints=int(n),
                          fft=int(fft),predicted=predicted,residual=int(n)-predicted))
    fan=log(root/'fan.log','Fanout21019')
    costs={(int(s[1]),s[2]):int(s[3]) for s in fan if s[0]=='fanout'}
    require(all(int(s[4])==3*int(s[1])+3 for s in fan if s[0]=='fanout'),'fanout arity')
    pool=[]
    for groups in (2,4,8,16):
        a,b=costs[groups,'false'],costs[groups,'true']
        pool.append(dict(groups=groups,baseline=a,shared=b,drop_pct=100*(1-b/a)))
    lines={}
    for mode in ('false','true'):
        slope,rem=divmod(costs[4,mode]-costs[2,mode],2)
        offset=costs[2,mode]-2*slope
        require(not rem and all(costs[g,mode]==offset+g*slope for g in (8,16)),'fanout prediction')
        lines[mode]=dict(offset=offset,slope=slope)
    return dict(fanout_lines=lines,core_columns=['clients','width','rank','constraints','public_including_one','fft'],
                core=rows,window_slopes=slopes,windows=spans,leaf_verifiers=pool)


def inner(root):
    raw=[line.split() for line in (root/'replay.log').read_text().splitlines() if line.strip()]
    pair=log(root/'pair.log','Pair21012')
    require([r[2] for r in raw if r[0]=='seed']==list(CASES),'seeds')
    require([r[1] for r in pair if r[0]=='alternate']==list(CASES),'alternate anchors')
    report={}
    starts=set()
    draws=set()
    for seed,k in zip(SEEDS,CASES):
        def rows(src,tag):
            return [r[2:] for r in src if r[:2]==[tag,k]]
        require(rows(raw,'allocation')==[[str(i)]+[p]*4 for i,p in enumerate(('2222','2444','4444'),2)],'policy')
        trace=rows(raw,'round')
        require([r[0] for r in trace]==['2','3','4'] and all(a[3]==b[2] for a,b in zip(trace,trace[1:])),'state')
        starts.add(trace[0][2])
        leaves=rows(pair,'pair')
        roots=rows(pair,'root')
        require([int(r[0]) for r in leaves]==[0,1,2,3,5,6,7,8,19,20,21,22],'leaf order')
        require([int(r[0]) for r in roots]==[4,9,23] and [int(r[4]) for r in leaves]==[0,1]*6,'root/order')
        for i,(_,draw,_,_,radius,exact) in enumerate(trace):
            draws.add(draw)
            total=sum(int(r[3]) for r in leaves[4*i:4*i+4])+int(roots[i][2])
            require(total==int(radius) and 0<=int(exact)<=total**2<=CAP**2,'residual')
        (budget,loss),=rows(raw,'result')
        require(sum(int(r[4]) for r in trace)==int(budget)<=3*CAP//2,'budget')
        times={str(n):(sum(int(r[2 if j in ORDER[:n] else 1]) for j,r in enumerate(leaves))+
                       sum(int(r[1]) for r in roots))/1e9 for n in (8,9)}
        report[k]=dict(seed=seed,radius=int(budget),nll=float(loss),inner_s=times)
    require(len(starts)==5 and len(draws)==1,'seed or data drift')
    return report


def summary(root):
    report=compile_audit(root)
    d=root/'seeds'
    cases=inner(d)
    rows=log(d/'boundary.log','Boundary21019')
    arms={'8':[],'9':[]}
    order=[]
    for row in rows:
        if row[0]=='arm':
            mode=row[1]
        elif row[0] in ('shape','batch-count','batch-slot','shared-msm','setup','checked','prove'):
            arms[mode].append(row)
            if row[0]=='prove':
                order.append((mode,row[1]))
    expected=[(str(8+(5*r+j+a)%2),f'{CASES[(j+r)%5]}_{r}')
              for r in range(3) for j in range(5) for a in (0,1)]
    require(order==expected,'draw order')
    headers={}
    report['seeds']=cases
    result=report['boundary']={}
    for mode,lines in arms.items():
        n=int(mode)
        layout(lines,n)
        require([s[1] for s in lines if s[0]=='shared-msm']==[mode],'MSM')
        checks=['honest','alternate-start','wrong-opening','wrong-round-0','wrong-start-0',
                'wrong-round-3','wrong-start-3','cross-panel']
        require([s[1] for s in lines if s[0]=='checked']==checks*5,'controls')
        (span,size,fft),=[map(int,s[1:]) for s in lines if s[0]=='shape']
        require(span==3 and size==417423+11740*n+2145*3 and fft==1<<(size+6).bit_length(),'shape')
        setup,=[int(s[1])/1e9 for s in lines if s[0]=='setup']
        verify=log(d/mode/'verify.log','HeteroVerify2105')
        require(sorted(tuple(r[1:]) for r in verify if r[0]=='rejected')==
                sorted((a,b) for a in CASES for b in CASES if a!=b),'header swaps')
        public=d/mode/'public'
        files=['key3.vk']+[k+'_0.bin' for k in CASES]
        pins=''.join(hashlib.sha256((public/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in files).encode()
        require(pins==(public/'pins').read_bytes(),'pins')
        for k,x in cases.items():
            times=[]
            proofs=set()
            for j in range(3):
                name=f'{k}_{j}'
                t,=[int(r[2])/1e9 for r in lines if r[:2]==['prove',name]]
                times.append(t)
                b=(public/(name+'.bin')).read_bytes()
                require(len(b)==288 and headers.setdefault(k,b)==b and
                        int.from_bytes(b[144:192],'big')==x['radius'],'statement')
                proofs.add((public/(name+'.proof')).read_bytes())
            require(len(proofs)==3 and {len(p) for p in proofs}=={388},'proofs')
            trials=[(int(r[2]),int(r[3])) for r in verify if r[:2]==['verify',k]]
            require([i for i,t in trials]==list(range(30)),'verify samples')
            x[mode]=dict(outer_s=times,serial_s=x['inner_s'][mode]+median(times),
                         verify_ms=median(t for i,t in trials)/1e6)
        result[mode]=dict(constraints=size,fft=fft,outer_setup_s=setup,pin=hashlib.sha256(pins).hexdigest(),
                          median_outer_s=median(t for x in cases.values() for t in x[mode]['outer_s']),
                          median_serial_s=median(x[mode]['serial_s'] for x in cases.values()),
                          verify_ms=median(x[mode]['verify_ms'] for x in cases.values()))
    result['eight_wins']=sum(x['8']['serial_s']<x['9']['serial_s'] for x in cases.values())
    result['serial_reduction_pct']=100*(1-result['8']['median_serial_s']/result['9']['median_serial_s'])
    diffs=[x['9']['serial_s']-x['8']['serial_s'] for x in cases.values()]
    result['seed_sign_flip_two_sided_p']=sum(
        abs(sum(a*b for a,b in zip(signs,diffs)))>=abs(sum(diffs))-1e-10
        for signs in product((-1,1),repeat=5))/32
    result['matched_draw_wins']=sum(
        x['inner_s']['8']+a<x['inner_s']['9']+b for x in cases.values()
        for a,b in zip(x['8']['outer_s'],x['9']['outer_s']))
    return report


if __name__=='__main__':
    print(json.dumps(summary(Path(sys.argv[1])),indent=2,allow_nan=False))
