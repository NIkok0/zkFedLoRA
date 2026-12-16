"""Audit matched rank runs from logs and the independently verifiable outer packets."""
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

from scale import seconds
from tree import log, require

RANKS = (4,5,8)
CAP = (16 << 32)//500


def audit(root):
    public = root/'public'
    names = [f'{r}/{name}' for r in RANKS for name in ('key3.vk','rep0.bin')]
    pins = ''.join(f'{hashlib.sha256((public/name).read_bytes()).hexdigest()}  {name}\n'
                   for name in names).encode()
    require((public/'pins').read_bytes()==pins, 'trust manifest')
    replay = [s.split() for s in (root/'replay.log').read_text().splitlines() if s.strip()]
    rows = [s for s in replay if s[0]=='training']
    require([(int(s[1]),int(s[2])) for s in rows]==
            [(r,n) for r in RANKS for n in range(1,5)], 'training coverage')
    require(len({s[3] for s in rows})==1 and len({s[4] for s in rows if s[2]=='1'})==1,
            'unmatched draws or first round')
    verify = log(root/'verify.log','RankVerify2104')
    report = {}
    for rank in RANKS:
        key = str(rank)
        folder = root/key
        inner = log(folder/'inner.log','StateInner210')
        outer = log(folder/'outer.log','Window2101')
        shape = [list(map(int,(s[1],s[3],s[5]))) for s in inner if s[0]=='links']
        require([(n,p) for n,_,p in shape]==[(1,5),(5,9)], 'public arity')
        require([s[-1] for s in inner if s[0]=='rejected']==['0','4'], 'opening controls')
        ids = list(range(10))+list(range(19,24))
        for tag in ('verified','inner_verify_ns','inner_bytes'):
            require(sorted(int(s[1]) for s in inner if s[0]==tag)==sorted(ids+list(range(13,18))),tag)
        def values(tag, index=2, parse=int):
            v = {int(s[1]):parse(s[index]) for s in inner if s[0]==tag}
            return [v[i] for i in ids]
        prove = values('verified',2,seconds)
        radii = values('verified',4)
        totals = [sum(radii[i:i+5]) for i in range(0,15,5)]
        require(totals==[int(s[5]) for s in rows if s[1]==key and s[2]!='1'],'radius binding')
        result, = [s for s in replay if s[:2]==['result',key]]
        require(max(totals)<=CAP and sum(totals)==int(result[2])<=3*CAP//2,'budget')
        shape_out, = [list(map(int,s[1:])) for s in outer if s[0]=='shape']
        require(shape_out[0]==3 and shape_out[2]==1<<(shape_out[1]+6).bit_length(),'outer shape')
        require([s[1] for s in outer if s[0]=='checked']==['honest','rollback','repeat','skip'],'controls')
        samples = [s for s in outer if s[0]=='prove']
        require([s[1] for s in samples]==['rep0','rep1','rep2'],'proof samples')
        raw = [(public/key/f'rep{i}.bin').read_bytes() for i in range(3)]
        require(len(set(raw))==1 and len(raw[0])==288,'header')
        h = [int.from_bytes(raw[0][i:i+48],'big') for i in range(0,288,48)]
        require(h[0]==2 and h[3]==sum(totals) and h[4]==0, 'header values')
        packets = [(public/key/f'rep{i}.proof').read_bytes() for i in range(3)]
        require(len(set(packets))==3 and len(set(map(len,packets)))==1,'proof draws')
        require(verify.count(['rejected',key,'key','and','header'])==1,'rank substitution')
        times = [(int(s[2]),int(s[3])) for s in verify if s[:2]==['verify',key]]
        require([i for i,_ in times]==list(range(30)) and min(t for _,t in times)>0,'verification')
        outer_s = [int(s[2])/1e9 for s in samples]
        setup, = [int(s[1])/1e9 for s in outer if s[0]=='setup']
        report[rank] = dict(heldout_nll=float(result[3]), radii=totals,
            inner_constraints=[s[1] for s in shape],inner_prove_s=sum(prove),
            inner_setup_s=sum(seconds(s[2]) for s in inner if s[0]=='setup'),
            inner_verify_sum_ms=sum(values('inner_verify_ns'))/1e6,
            inner_proof_total_B=sum(values('inner_bytes')),
            outer_constraints=shape_out[1],fft=shape_out[2],outer_setup_s=setup,
            outer_prove_s=outer_s,outer_median_s=median(outer_s),
            outer_peak_KiB=max(int(s[3]) for s in samples),
            outer_verify_median_ms=median(t for _,t in times)/1e6,
            outer_proof_B=len(packets[0]),header_B=len(raw[0]),
            serial_prove_s=sum(prove)+median(outer_s))
    return dict(seed=27602,rounds=[2,3,4],pin_sha256=hashlib.sha256(pins).hexdigest(),ranks=report)


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
