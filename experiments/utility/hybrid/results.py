"""Audit round checkpoints, compare identical logical tasks and price each deployment."""
from pathlib import Path
from statistics import median
import sys
from run_hybrid import ARMS, CAP, SEEDS, LAYERS, check, read
from plan import BASE, fit, HORIZON
from report import save


def audit(folder):
    all_rows=[]
    for p in CAP:
        for seed in SEEDS:
            heads=dict.fromkeys(ARMS,'genesis')
            prev=None
            ranks=dict.fromkeys(LAYERS,8)
            for n in range(1,5):
                file=f'{seed}-{p}-{n}.json'
                rows=read(folder/file)
                heads=check(rows,seed,p,n,prev,heads)
                prior=read(BASE/file)
                for r in rows:
                    old=next(x for x in prior if x['layer']==r['layer'] and x['arm']=='padded')
                    assert all(old[f]==r[f] for f in ('start','end','binding','ri','ro','param','act'))
                    assert (r['ci']==CAP[p])==(old['wire']==r['wire'])
                    assert r['ri']==ranks[r['layer']]
                    assert (r['rank'],r['out'])==(r['ci'],r['co'])
                    assert r['cache'] in ('hit','new','reload')
                    assert 0<r['constraints']<=r['domain']
                for r in rows:
                    ranks[r['layer']]=r['ro']
                all_rows.extend(rows)
                prev=rows[0]
    assert len(all_rows)==len({r['proof'] for r in all_rows})==len({r['state'] for r in all_rows})==96
    return all_rows


def shape(x):
    return x['clients'],x['ci']


def cost(x):
    return (x['gen']+x['verify'])/1000


def price(raw,other):
    return [cost(a) if shape(a)!=shape(b) else (cost(a)+cost(b))/2 for a,b in zip(raw,other,strict=True)]


def threshold(delta,saving):
    if saving<=0:
        return None
    k=max(1,int(delta/saving)+1)
    while k*saving<=delta:
        k+=1
    while k>1 and (k-1)*saving>delta:
        k-=1
    return k


def analyze(folder):
    rows=audit(folder)
    plan=fit()
    deployments=[]
    comparison=[]
    seeds=[]
    projections=[]
    menus=[]
    diagnostics=[]
    for p in CAP:
        x,y=[[r for r in rows if r['policy']==p and r['arm']==a] for a in ARMS]
        assert len(x)==len(y)==24
        assert all(a['layer']==b['layer'] and a['binding']==b['binding'] for a,b in zip(x,y))
        pairs=[(a,b) for a,b in zip(x,y) if shape(a)!=shape(b)]
        assert len(pairs)==(10 if p=='svd' else 8)
        for label,sub in [('routed',pairs),('same',[(a,b) for a,b in zip(x,y) if shape(a)==shape(b)])]:
            diffs=[cost(a)-cost(b) for a,b in sub]
            diagnostics.append(dict(policy=p,comparison=label,pairs=len(diffs),wins=sum(t>0 for t in diffs),
                median_s=median(diffs),sum_s=sum(diffs),first_single=sum(a['state']==r['state'] for a,b in sub for r in rows[::2])))
        # First cold acquisition for every required shape, shared across identical arms.
        first={}
        for r in rows:
            if r['policy']==p:
                first.setdefault(shape(r),r)
        assert len(first)==3
        for arm,g,other in [('single',x,y),('hybrid',y,x)]:
            unique=sorted(set(map(shape,g)))
            startup=sum(first[s]['compile']+first[s]['setup'] for s in unique)
            launch=sum(first[s]['acquire_s'] for s in unique)
            warm=sum(price(g,other))
            deployments.append(dict(policy=p,arm=arm,proofs=len(g),shapes=len(unique),
                constraints=sum(r['constraints'] for r in g),startup_s=startup,acquisition_s=launch,
                prove_s=sum(r['gen'] for r in g)/1000,verify_ms=sum(r['verify'] for r in g),
                raw_warm_s=sum(map(cost,g)),normalized_warm_s=warm,one_block_s=launch+warm,
                setup_events=sum(r['cache']=='new' for r in g),reloads=sum(r['cache']=='reload' for r in g),
                observed_keys=len({r['vk'] for r in g})))
        a,b=deployments[-2:]
        delta=b['acquisition_s']-a['acquisition_s']
        compute=b['startup_s']-a['startup_s']
        saving=a['normalized_warm_s']-b['normalized_warm_s']
        raw=a['raw_warm_s']-b['raw_warm_s']
        k=threshold(delta,saving)
        choices=[r for r in plan if r['policy']==p]
        predicted=min(choices,key=lambda r:r['score_s'])
        planned='single' if predicted['extra']==0 else 'hybrid'
        comparison.append(dict(policy=p,routed=len(pairs),gap_s=delta,compute_gap_s=compute,
            saved_s=saving,raw_saved_s=raw,blocks=k,raw_blocks=threshold(delta,raw),
            compute_blocks=threshold(compute,saving),plan=planned,
            saving_at_20_s=HORIZON*saving-delta,raw_saving_at_20_s=HORIZON*raw-delta))
        for seed in SEEDS:
            gain=sum(cost(a)-cost(b) for a,b in pairs if a['seed']==seed)
            seeds.append(dict(policy=p,seed=seed,saving_s=gain,leave_one_out_blocks=threshold(delta,(saving-gain)*1.5)))
        for h in sorted({1,2,5,10,20,50,100,200,500,1000}|({max(1,k-1),k} if k else set())):
            single=a['acquisition_s']+h*a['normalized_warm_s']
            hybrid=b['acquisition_s']+h*b['normalized_warm_s']
            projections.append(dict(policy=p,blocks=h,rounds=12*h,single_s=single,hybrid_s=hybrid,
                savings_pct=100*(single-hybrid)/single,raw_saving_s=h*raw-delta))
            opt=min(choices,key=lambda r:r['startup_s']+h*r['warm_s'])
            menus.append(dict(policy=p,blocks=h,extra_clients=opt['extra'],small=opt['small'],high=opt['high'],
                predicted_s=opt['startup_s']+h*opt['warm_s']))
    for name,data in [('deployments',deployments),('comparisons',comparison),('projection',projections),
                      ('sensitivity',seeds),('planner',menus),('pair_diagnostics',diagnostics)]:
        save(folder/(name+'.csv'),data)
    for r in comparison:
        print(r)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    analyze(Path(sys.argv[1]))
