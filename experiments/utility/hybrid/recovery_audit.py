"""Separate process recovery charges from the planned deployment costs."""
import sys
from pathlib import Path
from results import audit, shape, cost, CAP, save


def session(r):
    # Boundary of the published P3.2.25 run. 17 records were restored.
    return 'restart' if (r['policy']=='dual' and
        (r['seed']==34108 or (r['seed']==34107 and r['round']>=2))) else 'initial'


def summarize(rows,folder):
    events=[]
    groups=[]
    pairs=[]
    for p in CAP:
        g=[r for r in rows if r['policy']==p]
        seen={}
        for r in g:
            key=session(r),shape(r)
            if key in seen:
                assert seen[key]==r['vk'] and r['cache']=='hit'
            else:
                assert r['cache']=='new'
                seen[key]=r['vk']
                events.append({k:r[k] for k in ('policy','seed','round','layer','clients','ci','vk',
                    'constraints','domain','compile','setup','acquire_s')}|dict(session=session(r)))
        assert len(seen)==len(set(seen.values()))==(6 if p=='dual' else 3)
        for a,b in zip(g[::2],g[1::2],strict=True):
            x,y=(a,b) if a['arm']=='single' else (b,a)
            assert session(x)==session(y)
            assert (x['wire']==y['wire'])==(shape(x)==shape(y))==(x['vk']==y['vk'])
            assert x['commit']==y['commit']
            pairs.append(dict(policy=p,session=session(x),seed=x['seed'],round=x['round'],
                layer=x['layer'],clients=x['clients'],ri=x['ri'],ro=x['ro'],
                single=x['ci'],hybrid=y['ci'],first=a['arm'],single_s=cost(x),hybrid_s=cost(y),
                raw_saving_s=cost(x)-cost(y),adjusted_saving_s=cost(x)-cost(y) if x['ci']!=y['ci'] else 0))
        for name in ('initial','restart'):
            group=[r for r in pairs if r['policy']==p and r['session']==name]
            if not group:
                continue
            calls=[r for r in events if r['policy']==p and r['session']==name]
            extra=sum(r['acquire_s'] for r in calls if r['ci']!=CAP[p])
            gain=sum(r['adjusted_saving_s'] for r in group)
            groups.append(dict(policy=p,session=name,rounds=len(group)//2,proofs=2*len(group),
                single_start_s=sum(r['acquire_s'] for r in calls if r['ci']==CAP[p]),
                hybrid_start_s=sum(r['acquire_s'] for r in calls),extra_s=extra,
                routed_pairs=sum(r['single']!=r['hybrid'] for r in group),
                raw_saving_s=sum(r['raw_saving_s'] for r in group),adjusted_saving_s=gain))
    assert len(pairs)==48 and sum(g['proofs'] for g in groups if g['session']=='restart')==28
    save(folder/'acquisitions.csv',events)
    save(folder/'sessions.csv',groups)
    save(folder/'pairs.csv',pairs)
    print('Verified log consistency: 96 proofs in 24 rounds, 48 pairs.')
    print('Max parameter and activation errors:',max(r['param'] for r in rows),max(r['act'] for r in rows))
    print((folder/'sessions.csv').read_text())


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    path=Path(sys.argv[1])
    summarize(audit(path),path)
