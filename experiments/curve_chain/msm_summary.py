"""Audit matched five-slot outer proofs. No inference from inner timings."""
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

from hybrid_summary import ORDER,layout
from range_replay import CASES
from tree import log,require


def shape(rows,n,msm):
    layout(rows,n)
    require([r[1] for r in rows if r[0]=='shared-msm']==([str(n)] if msm else []),'MSM flag')
    (span,size,fft),=[map(int,r[1:]) for r in rows if r[0]=='shape']
    require(span==3 and fft==1<<(size+6).bit_length(),'domain')
    return [size,fft]


def sweep(root):
    def read(mode,n):
        return shape(log(root/f'{mode}{n}.log','Window2101'),n,mode in ('msm','combined'))
    ablation={m:read(m,5) for m in ('baseline','hash','msm','combined')}
    require(ablation['baseline'][0]==529880 and ablation['hash'][0]==526100,'previous counts')
    sizes=[read('combined',n) for n in range(13)]
    # Each mixed frame needs a second pair of fixed bases.
    mixed=[sum(0<sum(4*r+i in ORDER[:n] for i in range(4))<4 for r in range(3)) for n in range(13)]
    per_slot,rem=divmod(sizes[12][0]-sizes[0][0],12)
    per_mix=sizes[1][0]-sizes[0][0]-per_slot
    require(not rem and all(s[0]==sizes[0][0]+per_slot*n+per_mix*mixed[n]
                            for n,s in enumerate(sizes)),'unexplained constraints')
    require(sizes[5][1]==524288,'five-slot threshold')
    return dict(mixed_frames=mixed,per_batch=per_slot,per_mixed_frame=per_mix,
                five_slot_ablation=ablation,combined_sweep=sizes,
                max_small_domain_prefix=max(i for i,s in enumerate(sizes) if s[1]==524288))


def summary(root):
    result=sweep(root)
    inner=log(root/'pair.log','Pair21012')
    require([r[1] for r in inner if r[0]=='alternate']==list(CASES),'paths')
    replay=[r.split() for r in (root/'replay.log').read_text().splitlines()]
    headers={}
    for mode in ('baseline','combined','eight'):
        n=8 if mode=='eight' else 5
        folder=root/mode
        public=folder/'public'
        rows=log(folder/'outer.log','Window2101')
        verify=log(folder/'verify.log','HeteroVerify2105')
        expected=result['combined_sweep'][n] if mode=='eight' else result['five_slot_ablation'][mode]
        require(shape(rows,n,mode!='baseline')==expected,'layout drift')
        checks=['honest','alternate-start','wrong-opening']
        if mode!='baseline':
            checks+=['wrong-round-0','wrong-start-0','wrong-round-3','wrong-start-3']
        require([r[1] for r in rows if r[0]=='checked']==(checks+['cross-panel'])*4,'solver checks')
        require(sorted(tuple(r[1:]) for r in verify if r[0]=='rejected')==
                sorted((a,b) for a in CASES for b in CASES if a!=b),'header checks')
        names=['key3.vk']+[k+'_0.bin' for k in CASES]
        pins=''.join(hashlib.sha256((public/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in names).encode()
        require((public/'pins').read_bytes()==pins,'manifest')
        setup,=[int(r[1])/1e9 for r in rows if r[0]=='setup']
        paths={}
        for k in CASES:
            leaves=[r for r in inner if r[:2]==['pair',k]]
            roots=[r for r in inner if r[:2]==['root',k]]
            require([int(r[2]) for r in leaves]==[0,1,2,3,5,6,7,8,19,20,21,22] and
                    [int(r[2]) for r in roots]==[4,9,23],'nodes')
            radius=sum(int(r[5]) for r in leaves)+sum(int(r[4]) for r in roots)
            reported,=[int(r[2]) for r in replay if r[:2]==['result',k]]
            require(radius==reported,'replay radius')
            times=[]
            proofs=set()
            for j in range(3):
                name=f'{k}_{j}'
                t,=[int(r[2])/1e9 for r in rows if r[:2]==['prove',name]]
                times.append(t)
                raw=(public/(name+'.bin')).read_bytes()
                require(len(raw)==288 and headers.setdefault(k,raw)==raw and
                        int.from_bytes(raw[144:192],'big')==radius,'statement')
                proofs.add((public/(name+'.proof')).read_bytes())
            require(len(proofs)==3 and {len(p) for p in proofs}=={388},'proof encoding')
            trials=[(int(r[2]),int(r[3])) for r in verify if r[:2]==['verify',k]]
            require([i for i,t in trials]==list(range(30)),'verify repetitions')
            paths[k]=dict(outer_s=times,median_s=median(times),verify_ms=median(t for i,t in trials)/1e6)
        result[mode]=dict(pin=hashlib.sha256(pins).hexdigest(),paths=paths,outer_setup_s=setup,
                          median_outer_s=median(t for p in paths.values() for t in p['outer_s']),
                          median_verify_ms=median(p['verify_ms'] for p in paths.values()))
    result['outer_reduction_pct']=100*(1-result['combined']['median_outer_s']/result['baseline']['median_outer_s'])
    return result


if __name__=='__main__':
    print(json.dumps(summary(Path(sys.argv[1])),indent=2,allow_nan=False))
