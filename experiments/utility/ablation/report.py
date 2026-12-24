from pathlib import Path
import csv,hashlib,json,math
from statistics import mean
R=Path(__file__).resolve().parents[2]/'results/utility/ablation'
def sha(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def save(f,rows):
    with (R/f).open('w') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def report():
    assert __debug__
    with (R/'windows.csv').open() as f:
        windows=[[int(s),int(c) if c.isdigit() else c,int(j),int(i),d] for s,c,j,i,d in list(csv.reader(f))[1:]]
    assert len(windows)==1184==len({x[-1] for x in windows})==len({x[-2] for x in windows})
    arms=['param','act','dual','adaptive']
    data=[];seeds=[];search=[]
    for seed in range(33201,33213):
        d=json.loads((R/f'{seed}.json').read_text())
        assert d['manifest']==sha(windows) and d['complete'] and seed==d['seed'] and d['checksum']==sha(d['rows'])
        assert len(d['rows'])==4 or not d['rows'][-1]['accepted']
        for j,r in enumerate(d['rows'],1):
            assert r['round']==j and r['n']==[4,11,4,11][j-1]
            assert r['accepted']==('adaptive' in r['results'])
            assert r['accepted'] or j==len(d['rows'])
            search.append(dict(seed=seed,round=j,clients=r['n'],exact_nll=r['exact_nll'],
                   base_s=sum(t for k,rank,t in r['search'] if rank==8),
                   extra_s=sum(t for k,rank,t in r['search'] if rank>8),
                   extra_trials=sum(rank>8 for k,rank,t in r['search']),accepted=r['accepted']))
            for arm in arms:
                if arm not in r['results']:
                    assert arm=='adaptive'
                    continue
                a=r['results'][arm]
                layers=list(a['layers'].values())
                assert set(a['layers'])=={'out_proj','v_proj'} and a['kl']>=-1e-12
                assert math.isclose(a['nll'],r['exact_nll']+a['delta'],abs_tol=1e-12)
                for x in layers:
                    assert (x['p']<=.002)==x['pass_p'] and (x['a']<=.002)==x['pass_a']
                    assert x['rank']==8 or (arm=='adaptive' and 9<=x['rank']<=12)
                p=all(x['pass_p'] for x in layers)
                b=all(x['pass_a'] for x in layers)
                assert arm!='adaptive' or p and b
                data.append(dict(seed=seed,round=j,arm=arm,pass_p=int(p),pass_a=int(b),both=int(p and b),
                    max_p=max(x['p'] for x in layers),max_a=max(x['a'] for x in layers),
                    max_rank=max(x['rank'] for x in layers),kl=a['kl'],abs_nll=abs(a['delta']),nll=a['nll']))
        for arm in arms:
            v=[x for x in data if x['arm']==arm and x['seed']==seed]
            if v:seeds.append(dict(seed=seed,arm=arm,rounds=len(v),passed=sum(x['both'] for x in v),
                  kl=mean(x['kl'] for x in v),abs_nll=mean(x['abs_nll'] for x in v)))
    summary=[];tests=[]
    for arm in arms:
        a=[x for x in data if x['arm']==arm]
        v=[x for x in seeds if x['arm']==arm]
        summary.append(dict(arm=arm,rounds=len(a),both=sum(x['both'] for x in a),
            p_only=sum(x['pass_p']-x['both'] for x in a),a_only=sum(x['pass_a']-x['both'] for x in a),
            neither=sum(not(x['pass_p'] or x['pass_a']) for x in a),
            seeds_with_failure=12-sum(x['passed']==len([r for r in search if r['seed']==x['seed']]) for x in v),
            mean_kl=mean(x['kl'] for x in v),mean_abs_nll=mean(x['abs_nll'] for x in v),
            max_p=max(x['max_p'] for x in a),max_a=max(x['max_a'] for x in a)))
    for arm in arms[:2]:
        for field in ['kl','abs_nll']:
            gaps=[x[field]-y[field] for x in seeds for y in seeds if x['seed']==y['seed'] and x['arm']=='dual' and y['arm']==arm]
            assert len(gaps)==12
            win=sum(t<0 for t in gaps);loss=sum(t>0 for t in gaps);n=win+loss
            p=min(1,2*sum(math.comb(n,i) for i in range(min(win,loss)+1))/2**n)
            tests.append(dict(control=arm,metric=field,dual_wins=win,ties=12-n,delta=mean(gaps),p=p))
    h=0
    for i,x in enumerate(sorted(tests,key=lambda x:x['p'])):
        h=max(h,min(1,x['p']*(4-i)))
        x['holm']=h
    for f,rows in [('rounds',data),('search',search),('seeds',seeds),('summary',summary),('tests',tests)]:save(f+'.csv',rows)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    report()
