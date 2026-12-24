"""P328 hierarchical resampling. One draw is shared across all loads of a shape."""
import csv
import numpy as np
from experiment import GROUPS,R,RS,json,worker,configure
from plan import freeze,MENUS

POLICIES=['hybrid','expected','robust']
CELLS=[(c,r) for c in RS for r in RS if r<=c]

def obtain(w,n,i):
    configure(i)
    f=worker.R/f'bench-{w}-{n}.json'
    d=json.loads(f.read_text())
    worker.check(w,n,d,json.loads((R/f'scan-{w}-{n}.json').read_text()))
    assert len(d['blocks'])==6
    cold=sorted(d['sessions'][0]['cold'],key=lambda x:x['c'])
    init=[x['compile']+x['setup'] for x in cold]
    online=[]
    for block in d['blocks']:
        rows=sorted(block['rows'],key=lambda x:(x['c'],x['r']))
        assert [(x['c'],x['r']) for x in rows]==CELLS
        online.append([x['prove']+x['verify'] for x in rows])
    return init,np.reshape(online,(3,2,6))

def costs(cold,warm,ps):
    # B x menus x ranks. Each rank requests the smallest covering capacity.
    route=[[CELLS.index((min(c for c in m if c>=r),r)) for r in RS] for m in MENUS]
    startup=cold@np.array([[int(c in m) for m in MENUS] for c in RS])
    return (warm[:,route]@np.array([p['counts'] for p in ps]).T+startup[:,:,None]).transpose(0,2,1)

def simulate(w,n,ps,rng,B=5000):
    cold,warm=map(np.array,zip(*(obtain(w,n,i) for i in range(3))))
    a=rng.integers(0,3,(B,3))
    b=rng.integers(0,3,(B,3,3))
    # For each sampled session, draw three intact forward/reverse pairs.
    boot_cold=np.median(cold[a],axis=1)
    boot_warm=np.median(warm[a[:,:,None],b].reshape(B,18,6),axis=1)
    t=costs(np.vstack([np.median(cold,axis=0),cold,boot_cold]),
            np.vstack([np.median(warm,axis=(0,1,2)),np.median(warm,axis=(1,2)),boot_warm]),ps)
    regret=100*(t/t.min(axis=2,keepdims=True)-1)
    selected=np.array([[p[s] for s in POLICIES] for p in ps])
    return t[:4],regret[:,np.arange(len(ps))[:,None],selected]

def summary(x):
    avg=x.mean(axis=1)
    worst=x.max(axis=1)
    passes=(avg<=3)&(worst<=10)
    return {s:dict(mean=float(avg[0,i]),maximum=float(worst[0,i]),
        hits=int((x[0,:,i]==0).sum()),session_mean=avg[1:4,i].tolist(),
        session_max=worst[1:4,i].tolist(),joint_rate=float(passes[4:,i].mean()),
        mean_p025_p50_p975=np.percentile(avg[4:,i],[2.5,50,97.5]).tolist(),
        max_p025_p50_p975=np.percentile(worst[4:,i],[2.5,50,97.5]).tolist(),
        passed=bool(passes[0,i] and passes[4:,i].mean()>=.95))
        for i,s in enumerate(POLICIES)}

def report():
    locked=json.loads((R/'lock.json').read_text())
    assert locked==freeze()
    rng=np.random.default_rng(328)
    rows=[]; held=[]; drift=[]; results={}
    for g,(w,n) in enumerate(GROUPS):
        ps=[p for p in locked if (p['w'],p['n'])==(w,n)]
        assert len(ps)==18
        t,x=simulate(w,n,ps,rng)
        results[f'{w}-{n}']=summary(x)
        if g:
            held.append(x)
            drift.extend('-' in p['load'] for p in ps)
        for j,p in enumerate(ps):
            for k,scenario in enumerate(['pooled','session0','session1','session2']):
                row={key:p[key] for key in ['w','n','h','load']}
                row.update(split='test' if g else 'repeat',scenario=scenario,oracle=int(t[k,j].argmin()))
                for m in range(3):row[f'menu{m}_s']=t[k,j,m]
                for i,s in enumerate(POLICIES):
                    row[s+'_menu']=p[s]
                    row[s+'_pct']=x[k,j,i]
                rows.append(row)
    y=np.concatenate(held,axis=1)
    results['test']=summary(y)
    results['static']=summary(y[:,~np.array(drift)])
    results['drift']=summary(y[:,np.array(drift)])
    with (R/'replay.csv').open('w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    (R/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results['test'],indent=2))
if __name__=='__main__':report()
