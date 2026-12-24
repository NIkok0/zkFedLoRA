"""Evaluate the frozen menus, keeping crossover pairs together."""
from plan import R,freeze,route,menus,groups,save,json
from run import check
from statistics import median,mean
import random,csv,itertools

def replay(p,d,pairs):
    rs=groups[p['w'],p['n']]
    startup={x['c']:x['compile']+x['setup'] for x in d['sessions'][0]['cold']}
    rows=[x for pair in pairs for j in [2*pair,2*pair+1] for x in d['blocks'][j]['rows']]
    online={(c,r):median(x['prove']+x['verify'] for x in rows if (x['c'],x['r'])==(c,r))
            for c in rs for r in rs if r<=c}
    def cost(m):
        cold=sum(startup[c] for c in m)
        warm=sum(k*online[route(m,r),r] for k,r in zip(p['counts'],rs))
        return cold+warm
    ms=menus(rs)
    winner=min(ms,key=lambda m:(cost(m),len(m),m))
    out={k:p[k] for k in ('split','w','n','mix','h')}
    out.update(oracle='+'.join(map(str,winner)),best_s=cost(winner))
    for i,m in enumerate(ms):out['seconds_'+str(i)]=cost(m)
    for s,m in p['choices'].items():
        out[s+'_menu']='+'.join(map(str,m))
        out[s]=100*(cost(m)/out['best_s']-1)
    return out

def stats(a):
    return {'mean':mean(a),'max':max(a),'hits':a.count(0),'pass':mean(a)<=3 and max(a)<=10}

def write(name,rows):
    with (R/name).open('w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        out.writerows(rows)

def report():
    plans=json.loads((R/'lock.json').read_text())
    assert plans==freeze()
    full=[]; sensitivity=[]; pool=[]
    for (w,n),rs in groups.items():
        d=json.loads((R/f'bench-{w}-{n}.json').read_text())
        check(w,n,d,json.loads((R/f'scan-{w}-{n}.json').read_text()))
        assert len(d['blocks'])==6
        ps=[p for p in plans if (p['w'],p['n'])==(w,n)]
        full.extend(replay(p,d,[0,1,2]) for p in ps)
        for i in range(3):
            sensitivity.extend(dict(pair=i,**replay(p,d,[i])) for p in ps)
        if ps[0]['split']=='test':
            pool.append([[replay(p,d,pairs)['hybrid'] for p in ps]
                         for pairs in itertools.product(range(3),repeat=3)])
    write('replay.csv',full)
    write('pairs.csv',sensitivity)
    test=[x for x in full if x['split']=='test']
    assert len(test)==32 and len(pool)==4
    rng=random.Random(327)
    boots=[stats([v for choices in pool for v in rng.choice(choices)]) for _ in range(5000)]
    summary={s:stats([x[s] for x in test]) for s in plans[0]['choices']}
    summary['previous_primary']={s:stats([x[s] for x in test if x['h']==240 and x['mix']=='low'])
                                 for s in plans[0]['choices']}
    summary['pairs']=[stats([x['hybrid'] for x in sensitivity if x['split']=='test' and x['pair']==i]) for i in range(3)]
    summary['resample_pass']=mean(t['pass'] for t in boots)
    for field in ['mean','max']:
        v=sorted(t[field] for t in boots)
        summary['resample_'+field]=[v[i] for i in (125,2500,4874)]
    save(R/'summary.json',summary)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':report()
