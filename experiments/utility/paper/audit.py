"""P3.3.1 independent, offline replay of archived TinyStories measurements."""
from pathlib import Path
from statistics import mean,geometric_mean
import csv,hashlib,json,math

U=Path(__file__).resolve().parents[2]/'results'/'utility'
OUT=U/'paper'
OUT.mkdir(exist_ok=True)
def read(name):
    with (U/name).open() as f:return list(csv.DictReader(f))
def write(name,rows):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def key(row):
    return row['seed'],row['policy']
def unique(rows,fields):
    assert len({tuple(x[f] for f in fields) for x in rows})==1

def crossover():
    p,r,s=[read('cross_'+name+'.csv') for name in ('proofs','rounds','summary')]
    assert (len(p),len(r),len(s))==(256,128,32)
    assert len({x['proof'] for x in p})==256
    seeds=sorted({x['seed'] for x in s})
    assert len(seeds)==8
    backends=[]; chains=[]; util=[]
    for seed in seeds:
        ss=[x for x in s if x['seed']==seed]
        assert {x['policy'] for x in ss}=={'fft','gated','shared','dense'}
        unique(ss,['initial_nll','final_nll','final_ppl','exact_final_nll','final_kl'])
        y=ss[0]
        util.append(dict(seed=seed,initial=float(y['initial_nll']),final=float(y['final_nll']),
            exact=float(y['exact_final_nll']),nll_gap=float(y['final_nll'])-float(y['exact_final_nll']),
            kl=float(y['final_kl'])))
        for j in '1234':
            rr=[x for x in r if x['seed']==seed and x['round']==j]
            assert len(rr)==4
            unique(rr,['start','end','inputs','clients','nll','nll_exact','kl'])
            pp=[x for x in p if x['seed']==seed and x['round']==j]
            assert len(pp)==8 and all(x['inputs']==rr[0]['inputs'] for x in pp)
            for layer in ('out_proj','v_proj'):
                pair={x['policy']:x for x in pp if x['layer']==layer}
                assert len(pair)==4 and pair['fft']['mode']==pair['gated']['mode']
                assert pair['dense']['mode']=='dense' and pair['shared']['mode']=='shared'
                assert int(pair['fft']['domain'])==min(int(x['domain']) for x in pair.values())
        for a in ss:
            pp=[x for x in p if key(x)==key(a)]
            assert len(pp)==8
            for src,tgt in [('gen','prove_s'),('verify','verify_s')]:
                assert math.isclose(sum(float(x[src]) for x in pp)/1000,float(a[tgt]),abs_tol=1e-8)
            chains.append(dict(seed=seed,policy=a['policy'],prove_s=float(a['prove_s']),
                verify_ms=1000*float(a['verify_s']),wall_s=float(a['wall_s']),
                constraints=sum(int(x['constraints']) for x in pp),bytes=sum(int(x['size']) for x in pp)))
    write('chains.csv',chains)
    write('utility.csv',util)
    primary=[]
    for policy in ('dense','shared','gated','fft'):
        a=[x for x in chains if x['policy']==policy]
        backends.append(dict(policy=policy,**{f:mean(x[f] for x in a) for f in ('prove_s','verify_ms','wall_s','constraints','bytes')}))
        if policy not in ('dense','shared'):continue
        for field in ('prove_s','wall_s'):
            ratios=[x[field]/b[field] for x in chains if x['policy']=='fft' for b in a if b['seed']==x['seed']]
            wins=sum(v<1 for v in ratios)
            assert len(ratios)==8 and 1 not in ratios
            pval=min(1,2*sum(math.comb(8,i) for i in range(min(wins,8-wins)+1))/256)
            primary.append(dict(control=policy,outcome=field,wins=wins,
                saving_pct=100*(1-geometric_mean(ratios)),p=pval,
                loo_min_pct=min(100*(1-geometric_mean(ratios[:i]+ratios[i+1:])) for i in range(8))))
    running=0
    for i,a in enumerate(sorted(primary,key=lambda x:x['p'])):
        running=max(running,min(1,(4-i)*a['p']))
        a['holm']=running
        [ref]=[x for x in read('cross_metrics.csv') if x['control']==a['control'] and x['outcome']==a['outcome']]
        assert math.isclose(running,float(ref['holm_p'])) and math.isclose(a['saving_pct'],100*float(ref['geo_saving']))
    write('backend.csv',backends)
    write('contrasts.csv',primary)
    return {x['proof'] for x in p}

def capacity(seen):
    records=[]; grouped={}
    for policy in ('dual','svd'):
        for seed in (34102,34107,34108):
            for j in range(1,5):
                for folder in ('reuse','hybrid'):
                    d=json.loads((U/f'{folder}/{seed}-{policy}-{j}.json').read_text())
                    raw=json.dumps(d['data'],sort_keys=True,separators=(',',':')).encode()
                    assert hashlib.sha256(raw).hexdigest()==d['checksum']
                    assert len(d['data'])==4
                    for x in d['data']:
                        assert x['ok'] and x['proof'] not in seen
                        seen.add(x['proof'])
                        assert (seed,policy,j)==(x['seed'],x['policy'],x['round'])
                        assert x['ri']<=x['ci'] and x['ro']<=x['co']
                        assert 0<=x['param']<=.002 and 0<=x['act']<=.002
                        grouped.setdefault((policy,seed,j,x['layer']),[]).append(x)
    assert len(grouped)==48 and len(seen)==448
    for k,rows in grouped.items():
        unique(rows,['start','end','binding','ri','ro','clients','param','act'])
        assert {r['arm'] for r in rows}=={'dynamic','padded','single','hybrid'}
    for policy in ('dual','svd'):
        pairs=[{x['arm']:x for x in rows} for k,rows in grouped.items() if k[0]==policy]
        for folder,base,treatment in [('reuse','padded','dynamic'),('hybrid','single','hybrid')]:
            # Ignore incidental timing noise on exactly the same circuit shape.
            def diff(x):
                a,b=x[base],x[treatment]
                if all(a[k]==b[k] for k in ('ci','co','clients','mode')):return 0
                return (a['gen']+a['verify']-b['gen']-b['verify'])/1000
            delta=sum(map(diff,pairs))
            record=dict(policy=policy,study=folder,baseline=base,candidate=treatment,
                switched=sum(diff(x)!=0 for x in pairs),wins=sum(diff(x)>0 for x in pairs),
                saved_online_s=delta,max_param=max(x[base]['param'] for x in pairs),
                max_act=max(x[base]['act'] for x in pairs),cold_delta_s='',saving_240_pct='')
            if folder=='hybrid':
                ds={x['arm']:x for x in read('hybrid/deployments.csv') if x['policy']==policy}
                gap=float(ds[treatment]['acquisition_s'])-float(ds[base]['acquisition_s'])
                assert math.isclose(delta,float(ds[base]['normalized_warm_s'])-float(ds[treatment]['normalized_warm_s']))
                record.update(cold_delta_s=gap,saving_240_pct=100*(20*delta-gap)/(float(ds[base]['acquisition_s'])+20*float(ds[base]['normalized_warm_s'])))
            records.append(record)
    write('capacity.csv',records)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    capacity(crossover())
    print('PASS 448 distinct archived proof digests across three studies')
