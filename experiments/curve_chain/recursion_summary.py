"""Reconcile every verification call and the entire compiled outer window."""
import json
from pathlib import Path
import sys

from hybrid_summary import ORDER, layout
from range_replay import CASES
from tree import log, require

COUNTS=(0,1,4,5,12)
BATCH=['hash_start','marshal_end','hash_end','scalar_end','pedersen_start',
       'inverse_start','loop_start','loop_end']
COMMON=['msm_start','msm_end','base_end','add_end','main_pair_start','main_pair_end','end']


def read(root,mode,n):
    rows=log(root/f'{mode}{n}.log','Window2101')
    layout(rows,n)
    (span,size,domain),=[map(int,r[1:]) for r in rows if r[0]=='shape']
    require(span==3 and domain==1<<(size+6).bit_length(),'domain')
    return rows,[size,domain]


def trace(rows,n):
    it=iter((r[1],int(r[2])) for r in rows if r[0]=='trace')
    calls=[]
    prev=0
    for j in range(15):
        r,i=divmod(j,5)
        batch=i<4 and 4*r+i in ORDER[:n]
        stages=['start']+(BATCH if batch else ['scalar_end'])+COMMON
        marks={}
        for stage in stages:
            label,value=next(it)
            require(stage==label and value>=prev,'trace order')
            marks[stage]=prev=value
        cost={}
        for a,b in zip(stages,stages[1:]):
            cost[b]=marks[b]-marks[a]
        calls.append(cost)
    require(next(it,None) is None,'extra trace')
    return calls


def summary(root):
    pair=log(root/'pair.log','Pair21012')
    require([r[1] for r in pair if r[0]=='alternate']==list(CASES),'paths')
    require([(r[1],int(r[2])) for r in pair if r[0]=='pair']==
            [(case,node) for case in CASES for node in (0,1,2,3,5,6,7,8,19,20,21,22)],'pairs')
    shapes={}
    deltas=None
    for n in COUNTS:
        clean,shape=read(root,'clean',n)
        rows,other=read(root,'profile',n)
        def digest(lines):
            d,=[s[1] for s in lines if s[0]=='digest']
            require(len(bytes.fromhex(d))==32,'digest length')
            return d
        require(shape==other and digest(clean)==digest(rows),'instrumentation drift')
        calls=trace(rows,n)
        if n==0:
            base=calls
            remainder=shape[0]-sum(sum(c.values()) for c in calls)
        for j,(a,b) in enumerate(zip(base,calls)):
            diff={k:b.get(k,0)-a.get(k,0) for k in set(a)|set(b) if b.get(k,0)!=a.get(k,0)}
            r,i=divmod(j,5)
            if i<4 and 4*r+i in ORDER[:n]:
                if deltas is None:
                    deltas=diff
                require(diff==deltas,'slot cost changed')
            else:
                require(not diff,'unselected slot changed')
        require(remainder+sum(sum(c.values()) for c in calls)==shape[0],'outside verifier drift')
        shapes[n]=dict(constraints=shape[0],fft=shape[1],digest=digest(clean))
    names={'marshal_end':'encoding','hash_end':'hash','scalar_end':'scalar_conversion',
           'pedersen_start':'pedersen_subgroups','loop_start':'pairing_preparation',
           'loop_end':'miller_loop','msm_start':'pairing_final_check',
           'msm_end':'extra_msm','add_end':'commitment_add'}
    costs={names[k]:v for k,v in sorted(deltas.items())}
    require(sum(costs.values())==12496 and shapes[0]['constraints']==467400,'reference drift')
    budget=shapes[0]['fft']-7
    probes={}
    for n in (4,5,12):
        rows,(size,fft)=read(root,'reuse',n)
        require([s[1] for s in rows if s[0]=='checked']==
                ['honest','alternate-start','wrong-opening','cross-panel']*4,'controls')
        probes[n]=dict(constraints=size,fft=fft,saved=shapes[n]['constraints']-size,
                       excess=max(0,size-budget))
        require(probes[n]['saved']==756*n,'reuse drift')
    detail,shape=read(root,'detail',5)
    control,other=read(root,'control',5)
    require(shape==other and shape[0]==probes[5]['constraints'] and
            digest(detail)==digest(control),'reuse instrumentation drift')
    original=trace(read(root,'profile',5)[0],5)
    for j,(a,b) in enumerate(zip(original,trace(detail,5))):
        r,i=divmod(j,5)
        saved={k:a[k]-b[k] for k in a if a[k]!=b[k]}
        expected={'scalar_end':755,'msm_end':1} if i<4 and r*4+i in ORDER[:5] else {}
        require(saved==expected,'reuse attribution')
    return dict(reuse_saving_per_slot=dict(scalar_conversion=755,msm=1),shapes=shapes,outside_verifier=remainder,increment=costs,
                total=sum(costs.values()),budget=budget,reuse=probes)


if __name__=='__main__':
    print(json.dumps(summary(Path(sys.argv[1])),indent=2))
