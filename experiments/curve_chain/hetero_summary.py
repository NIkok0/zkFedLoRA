"""Audit the matched heterogeneous-rank experiment from logs and public packets."""
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

from scale import seconds
from tree import log, require

CASES = ('4444','8888','4455','4488','2458')
CAP = (16 << 32)//500


def audit(root):
    public = root/'public'
    names = ['key3.vk'] + [f'{k}_0.bin' for k in CASES]
    pins = ''.join(f'{hashlib.sha256((public/f).read_bytes()).hexdigest()}  {f}\n'
                   for f in names).encode()
    require((public/'pins').read_bytes()==pins,'pins')
    replay = [s.split() for s in (root/'replay.log').read_text().splitlines() if s.strip()]
    rows = [s for s in replay if s[0]=='round']
    require([(s[1],int(s[2])) for s in rows]==[(k,n) for k in CASES for n in (2,3,4)],'rounds')
    require(len({s[3] for s in rows})==1 and len({s[4] for s in rows if s[2]=='2'})==1,'matched inputs')
    inner = log(root/'inner.log','HeteroInner2105')
    padding = log(root/'padding.log','Padding2105')
    require([s[1:] for s in padding if s[0]=='tags']==[[k,'15'] for k in CASES], 'policy tags')
    require([s[1:] for s in padding if s[0]=='padding']==
            [[r,f,'rejected'] for r in ('2','4','5') for f in ('A','B')], 'padding checks')
    outer = log(root/'outer.log','Window2101')
    verify = log(root/'verify.log','HeteroVerify2105')
    shapes = [list(map(int,s[1:])) for s in inner if s[0]=='shape']
    require([(n,p) for n,_,_,p in shapes]==[(1,5),(5,9)],'inner arity')
    shape, = [list(map(int,s[1:])) for s in outer if s[0]=='shape']
    require(shape[0]==3 and shape[2]==1<<(shape[1]+6).bit_length(),'outer domain')
    require([s[1] for s in outer if s[0]=='checked']==['honest','cross-panel']*5,'splicing')
    require(sorted((s[1],s[2]) for s in verify if s[0]=='rejected')==
            sorted((k,j) for k in CASES for j in CASES if k!=j),'header swaps')
    ids = list(range(10))+list(range(19,24))
    report = {}
    starts = set()
    for key in CASES:
        trajectory = [s for s in rows if s[1]==key]
        require(all(a[5]==b[4] for a,b in zip(trajectory,trajectory[1:])),'handoff')
        result, = [s for s in replay if s[:2]==['result',key]]
        nodes = sorted((int(s[2]),int(s[3])/1e9,int(s[4])) for s in inner if s[:2]==['verified',key])
        require([i for i,_,_ in nodes]==ids,'inner proofs')
        require([s[2] for s in inner if s[:2]==['rejected',key]]==['0','4'],'rank checks')
        totals = [sum(r for _,_,r in nodes[i:i+5]) for i in range(0,15,5)]
        require(totals==[int(s[6]) for s in trajectory] and sum(totals)==int(result[2]),'radii')
        require(sum(totals)<=3*CAP//2 and all(0<=int(s[7])<=r*r<=CAP**2
                for r,s in zip(totals,trajectory)),'budget')
        times = []
        packets = []
        headers = []
        for rep in range(3):
            name = f'{key}_{rep}'
            ns, = [int(s[2]) for s in outer if s[:2]==['prove',name]]
            times.append(ns/1e9)
            packets.append((public/f'{name}.proof').read_bytes())
            headers.append((public/f'{name}.bin').read_bytes())
        require(len(set(packets))==3 and len(set(map(len,packets)))==1,'randomized proofs')
        require(len(set(headers))==1 and len(headers[0])==288,'header equality')
        h = [int.from_bytes(headers[0][i:i+48],'big') for i in range(0,288,48)]
        require(h[0]==2 and h[3]==sum(totals) and h[4]==0,'public values')
        starts.add(h[1])
        checks = [(int(s[2]),int(s[3])) for s in verify if s[:2]==['verify',key]]
        require([i for i,_ in checks]==list(range(30)) and min(v for _,v in checks)>0,'verification')
        inner_s = sum(t for _,t,_ in nodes)
        report[key] = dict(heldout_nll=float(result[3]),radii=totals,
                           exact_sse=[int(s[7]) for s in trajectory],
                           inner_s=inner_s,outer_s=times,outer_median_s=median(times),
                           serial_s=inner_s+median(times),verify_ms=median(v for _,v in checks)/1e6,
                           proof_B=len(packets[0]),header_B=len(headers[0]))
    require(len(starts)==1,'initial commitment')
    setup, = [int(s[1])/1e9 for s in outer if s[0]=='setup']
    return dict(seed=27602,global_rank=8,inner_shapes=shapes,outer_shape=shape,
                inner_setup_s=sum(seconds(s[2]) for s in inner if s[0]=='setup'),
                outer_setup_s=setup,pin_sha256=hashlib.sha256(pins).hexdigest(),cases=report)


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
