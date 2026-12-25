"""Generate tables after offline cryptographic verification."""
import csv,math,json
from statistics import geometric_mean,mean,median
from paired import R,MODELS,MODES,LAYERS,SEEDS,read,base64

def write(name,rows):
    with (R/name).open('w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        out.writerows(rows)

def report():
    trials=[];pairs=[];seeds=[];summary=[];seen=set();rejected=[]
    for d,names in MODELS.items():
        for model in names:
            for seed in SEEDS:
                costs=dict.fromkeys(MODES,0.)
                complete=True
                for j in (1,2):
                    rec=read(R/f'{model}-{seed}-{j}.json')
                    meta=rec['meta']
                    if rec.get('rejected'):
                        rejected.append(meta)
                        complete=False
                        break
                    for k in LAYERS:
                        m=meta['metrics'][k]
                        pp=rec['pairs'][k]
                        assert len(pp)==2 and pp[0]['plan']==pp[1]['plan']
                        entry=dict(model=model,width=d,params=meta['params'],seed=seed,round=j,layer=k,
                                   **m,**meta['utility'],first=pp[0]['mode'])
                        for p in pp:
                            mode=p['mode']
                            info=read(R/f"key-{p['vk']}.json")
                            assert p['ok'] and p['digest'] not in seen
                            seen.add(p['digest'])
                            trials.append(dict(model=model,width=d,seed=seed,round=j,layer=k,
                                    mode=mode,vk=p['vk'],constraints=info['constraints'],domain=info['domain'],
                                    gen_ms=p['gen_ms'],verify_ms=p['verify_ms'],digest=p['digest'],
                                    proof_bytes=len(base64.b64decode(p['proof'])),public_bytes=p['public_bytes']))
                            entry[mode+'_ms']=p['gen_ms']
                            costs[mode]+=p['gen_ms']
                        pairs.append(entry)
                if complete:
                    seeds.append(dict(model=model,seed=seed,dense_ms=costs['dense'],shared_ms=costs['shared'],
                                      ratio=costs['shared']/costs['dense']))
            a=[x for x in seeds if x['model']==model]
            b=[x for x in pairs if x['model']==model]
            if not a:continue
            r=geometric_mean(x['ratio'] for x in a)
            summary.append(dict(model=model,width=d,params=b[0]['params'],seeds=len(a),
                   dense_s=mean(x['dense_ms'] for x in a)/1000,shared_s=mean(x['shared_ms'] for x in a)/1000,
                   saving_pct=100*(1-r),speedup=1/r,faster_seeds=sum(x['ratio']<1 for x in a),
                   pairs=len(b),wins=sum(x['shared_ms']<x['dense_ms'] for x in b),
                   max_p=max(x['param'] for x in b),max_a=max(x['act'] for x in b),
                   min_update=min(x['update_norm'] for x in b),min_client_gap=min(x['client_gap'] for x in b),
                   mean_abs_nll=mean(abs(x['nll']-x['exact_nll']) for x in b)))
    timing=[]
    for d in MODELS:
        for mode in MODES:
            a=[t for t in trials if t['width']==d and t['mode']==mode]
            if not a:continue
            keys=[read(R/f'key-{v}.json') for v in sorted(set(x['vk'] for x in a))]
            timing.append(dict(width=d,mode=mode,count=len(a),keys=len(keys),
                constraints=a[0]['constraints'],domain=a[0]['domain'],
                compile_s=sum(k['compile'] for k in keys),setup_s=sum(k['setup'] for k in keys),
                mean_gen_ms=mean(x['gen_ms'] for x in a),median_gen_ms=median(x['gen_ms'] for x in a),
                mean_verify_ms=mean(x['verify_ms'] for x in a),median_verify_ms=median(x['verify_ms'] for x in a)))
    assert len(seeds)+len(rejected)==12
    for name,rows in [('trials',trials),('pairs',pairs),('seeds',seeds),('summary',summary),('timing',timing)]:
        if rows:write(name+'.csv',rows)
    print(len(trials),'proofs',len(rejected),'rejections')
if __name__=='__main__':report()
