"""Reconcile the seven-round sweep, then score frozen schedules against new measurements."""
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

from mixed_summary import PLANS, R
from schedule import allowed, forecast, partitions, schedule
from tree import log, require


def label(plan):
    return ''.join(map(str,plan))


def audit(root):
    cal = root/'cal'
    model = forecast(cal)
    models = dict(dp=model, single=forecast(cal,single=True),
                  linear=forecast(cal,fft=False), margin10=model, cold=model)
    public = root/'public'
    names = [f'key{n}.vk' for n in range(1,8)] + ['s7_o0_r0.bin']
    pins = ''.join(f'{hashlib.sha256((public/name).read_bytes()).hexdigest()}  {name}\n'
                   for name in names).encode()
    require((public/'pins').read_bytes()==pins,'pin mismatch')
    replay = (root/'replay.log').read_text().splitlines()
    require([s.split()[:3] for s in replay if s.startswith('27603 ')]==
            [['27603','mid5',str(i)] for i in range(1,9)],'seed')
    require([s for s in replay if s.startswith('checked start')]==
            [f'checked start {i} 4 groups' for i in range(2,9)],'capture')
    inner = log(root/'inner.log','StateInner210')
    nodes = sorted((int(r[1]),int(r[4])) for r in inner if r[0]=='verified')
    require([i for i,_ in nodes]==list(range(44)), 'inner proofs')
    honest = nodes[:10]+nodes[19:]
    radii = [sum(v for _,v in honest[i:i+5]) for i in range(0,35,5)]
    require(max(radii)<=R and sum(radii)<=7*R//2, 'radius')
    spans, times, headers, sizes = {}, {}, {}, {}
    for n in range(1,8):
        rows = log(root/f'span{n}.log','Window2101')
        shape, = [list(map(int,r[1:])) for r in rows if r[0]=='shape']
        require(shape[0]==n and shape[2]==1<<(shape[1]+6).bit_length(),'domain')
        expected = ['honest']+(['rollback','repeat','skip'] if n>1 else [])
        require([r[1] for r in rows if r[0]=='checked']==expected+(['budget'] if n==2 else []),'solver')
        setup, = [int(r[1])/1e9 for r in rows if r[0]=='setup']
        proofs = [r for r in rows if r[0]=='prove']
        require([r[1] for r in proofs]==[f's{n}_o{o}_r0' for o in range(8-n)],'coverage')
        for off,(_,name,ns,rss) in enumerate(proofs):
            require(int(ns)>0 and int(rss)>0 and allowed(radii,off,n),'window')
            raw = (public/(name+'.bin')).read_bytes()
            require(len(raw)==288,'header size')
            headers[off,n] = [int.from_bytes(raw[i:i+48],'big') for i in range(0,288,48)]
            sizes[off,n] = len(raw)+(public/(name+'.proof')).stat().st_size
            times[off,n] = int(ns)/1e9
        spans[n] = dict(constraints=shape[1],fft=shape[2],setup=setup,
                        peak=max(int(r[3]) for r in proofs),
                        seconds=median(times[o,n] for o in range(8-n)))
    for (off,n),h in headers.items():
        last = headers[off+n-1,1]
        state,acc = (headers[off-1,1][2],headers[off-1,1][5]) if off else (headers[0,7][1],0)
        require(h==[off+2,state,last[2],sum(radii[off:off+n]),acc,last[5]],'commitments')
    verify = log(root/'verify.log','Sweep2103')
    plans = {}
    for plan in partitions(7):
        k = label(plan)
        require(verify.count(['controls',k])==1,'negative controls')
        trials = [(int(r[2]),int(r[3])) for r in verify if r[:2]==['verify',k]]
        require([t for t,_ in trials]==list(range(5)) and min(v for _,v in trials)>0,'trials')
        windows = [(sum(plan[:i]),n) for i,n in enumerate(plan)]
        plans[k] = dict(seconds=sum(times[w] for w in windows),
                        setup=sum(spans[n]['setup'] for n in set(plan)),
                        peak=max(spans[n]['peak'] for n in plan),
                        verify_ms=median(v for _,v in trials)/1e6,
                        wire_B=sum(sizes[w] for w in windows))
    require(len(plans)==64 and len(times)==28,'count')

    def compare(gib,profile,cold=False,margin=0,fixed=False):
        limit = gib*2**20
        def score(k):
            return plans[k]['seconds'] + (plans[k]['setup'] if cold else 0)
        best = min((k for k,v in plans.items() if v['peak']<=limit),key=score,default=None)
        if fixed:
            choices = [k for k in PLANS if all(profile[int(i)]['peak']<=limit for i in k)]
            pick = min(choices,key=lambda k:sum(profile[int(i)]['seconds'] for i in k),default=None)
        else:
            pick = label(schedule(profile,radii,gib,cold,margin) or ()) or None
        ok = pick is not None and plans[pick]['peak']<=limit
        return dict(plan=pick,actual_best=best,fits=ok,
                    regret_pct=100*(score(pick)/score(best)-1) if ok else None)

    budgets = {}
    for gib in (1.5,2,3,4,5,6,8):
        row = {k:compare(gib,v,k=='cold',.1 if k=='margin10' else 0) for k,v in models.items()}
        row['fixed'] = compare(gib,model,fixed=True)
        budgets[gib] = row
    probes = {}
    for rank in (4,8):
        rows = log(root/f'rank{rank}.log','RankProbe2103')
        inner_shapes = [list(map(int,r[1:])) for r in rows if r[0]=='inner']
        outer_shapes = [list(map(int,r[1:])) for r in rows if r[0]=='outer']
        require([(r,n,k) for r,n,_,k in inner_shapes]==[(rank,1,5),(rank,5,9)],'rank arity')
        require([(r,n) for r,n,_,_ in outer_shapes]==[(rank,n) for n in (1,3,6)],'probe')
        probes[rank] = dict(inner_constraints={n:c for _,n,c,_ in inner_shapes},
                            outer_constraints={n:c for _,n,c,_ in outer_shapes},
                            fft={n:f for _,n,_,f in outer_shapes})
    return dict(rank_probes=probes,pin_sha256=hashlib.sha256(pins).hexdigest(),calibration_seed=27601,
                evaluation_seed=27603,radii=radii,predicted=model,observed=spans,
                linear_missing={n:models['linear'][n] for n in (5,6)},
                layouts=plans,budgets_GiB=budgets)


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
