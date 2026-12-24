"""Descriptive timings from verified trial logs. Use loop.py first to check proofs."""
import csv
from collections import Counter
from statistics import mean,median
from loop import R,read,source,metadata,sha,token,fingerprint,base64,SEEDS,COUNTS,LAYERS

def save(name,rows):
    with (R/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def report():
    proofs=[];keys={};chains=[]
    for seed in SEEDS:
        d=source(seed)
        prev=sha(['p333',seed,d['manifest']])
        ranks=dict.fromkeys(LAYERS,8)
        for j,n in enumerate(COUNTS,1):
            rows=read(R/f'{seed}-{j}.json')
            assert len(rows)==2
            for k,x in zip(LAYERS,rows,strict=True):
                m=metadata(seed,j,k,ranks[k],d)
                assert m==x['meta'] and x['ok']
                assert token(m,prev,x['vk'],x['commit'])==x['state']==x['plan']['round_state']
                assert x['digest']==fingerprint(x['proof'])
                key=read(R/f"key-{x['vk']}.json")
                assert x['vk']==fingerprint(key['key']) and key['clients']==n and key['capacity']==9
                keys[x['vk']]=key
                prev=sha([x['state'],x['digest']])
                ranks[k]=m['ro']
                proofs.append(dict(seed=seed,round=j,layer=k,clients=n,ri=m['ri'],ro=m['ro'],
                    capacity=9,mode='dense' if key['dense'] else 'shared',constraints=key['constraints'],
                    domain=key['domain'],param=m['param'],act=m['act'],gen_ms=x['gen_ms'],
                    verify_ms=x['verify_ms'],proof_bytes=len(base64.b64decode(x['proof'])),
                    public_bytes=x['public_bytes'],digest=x['digest'],vk=x['vk']))
        p=proofs[-8:]
        chains.append(dict(seed=seed,proofs=len(p),head=prev,prove_s=sum(x['gen_ms'] for x in p)/1000,
            verify_ms=sum(x['verify_ms'] for x in p),max_param=max(x['param'] for x in p),
            max_act=max(x['act'] for x in p),max_rank=max(x['ro'] for x in p)))
    assert len({x['digest'] for x in proofs})==96 and len({x['head'] for x in chains})==12
    assert Counter((x['ri'],x['ro']) for x in proofs)=={(8,8):94,(8,9):1,(9,8):1}
    summary=[]
    for n in (4,11,0):
        p=[x for x in proofs if not n or x['clients']==n]
        init=[v for v in keys.values() if not n or v['clients']==n]
        summary.append(dict(clients=n or 'all',proofs=len(p),keys=len(init),
             compile_s=sum(x['compile'] for x in init),setup_s=sum(x['setup'] for x in init),
             prove_s=sum(x['gen_ms'] for x in p)/1000,verify_s=sum(x['verify_ms'] for x in p)/1000,
             mean_prove_ms=mean(x['gen_ms'] for x in p),median_prove_ms=median(x['gen_ms'] for x in p),
             mean_verify_ms=mean(x['verify_ms'] for x in p),median_verify_ms=median(x['verify_ms'] for x in p),
             proof_bytes=sum(x['proof_bytes'] for x in p),public_bytes=sum(x['public_bytes'] for x in p)))
    save('proofs.csv',proofs)
    save('chains.csv',chains)
    save('summary.csv',summary)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks required')
    report()
