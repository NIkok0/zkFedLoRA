"""Audit saved trajectories and replay deterministic stopping policies."""
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean,median

HERE=Path(__file__).resolve().parent
SEEDS=range(27601,27604)
MODES=('flat','mid4','mid5','mid8','factor')
LAYERS=('out_proj','v_proj')
POLICIES=('uniform','8','16','32','64','128','oracle')
TAU=(16*65536**2)**2//500**2
R=math.isqrt(TAU)


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def write(name,rows):
    with (HERE/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


def radii(errors):
    require(len(errors)==5 and min(errors)>=0,'node errors')
    return [math.isqrt(e-1)+1 if e else 0 for e in errors]


def decision(errors,policy):
    needs=radii(errors)
    if policy=='uniform':
        allocated=[R//5]*5
    elif policy=='oracle':
        allocated=needs
    else:
        step=R//int(policy)
        allocated=[((x+step-1)//step)*step for x in needs]
    ok=sum(allocated)<=R and all(a>=b for a,b in zip(allocated,needs))
    return ok,sum(allocated)/R


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def extract(work):
    from numeric import product,squared,compress
    flat={}
    for seed in SEEDS:
        for mode in MODES:
            for i in range(1,9):
                row=json.loads((work/f'{seed}-{mode}-{i}.json').read_bytes())
                require((row['seed'],row['mode'],row['round'],row['threshold'])==(seed,mode,i,TAU),'run mismatch')
                require(digest(row['final'])==row['after'],'state drift')
                for layer in LAYERS:
                    raw=row['clients'][layer]
                    xs=[product(a) for a in raw]
                    inp=5 if layer=='v_proj' and mode!='factor' and i>1 else 4
                    out=5 if layer=='v_proj' and mode!='factor' else 4
                    require(len(xs)==16 and all(len(a['a'])==64*inp for a in raw),'clients')
                    obj=row['final'][layer]
                    require(len(obj['a'])==64*out,'output rank')
                    y=product(obj)
                    if mode=='flat':
                        flat[i,layer]=y
                    exact=squared(sum(xs)-16*y)
                    err=row['metrics'][layer]
                    require(exact==err['sse'],'wrong SSE')
                    errors=err['errors']
                    if mode.startswith('mid'):
                        parts=[sum(xs[j:j+4]) for j in range(0,16,4)]
                        recon=[4*product(compress(p,4,int(mode[3:]))) for p in parts]
                        require([squared(a-b) for a,b in zip(parts,recon)]+[squared(sum(recon)-16*y)]==errors,'wrong partial SSE')
                        require(compress(sum(recon),16,out)==obj,'wrong root')
                    elif mode=='flat':
                        require(compress(sum(xs),16,out)==obj,'wrong flat')
                    yield dict(seed=seed,mode=mode,round=i,layer=layer,sources='|'.join(map(str,row['sources'])),
                               initial=row['initial'],nll=row['nll'],before=row['before'],after=row['after'],
                               input_hash=digest(raw),sse=exact,node_sse='|'.join(map(str,errors)),
                               drift_sq=squared(y-flat[i,layer]))


def analyze(rows):
    index={}
    starts={}
    draws={}
    for row in rows:
        s,m,i,l=int(row['seed']),row['mode'],int(row['round']),row['layer']
        key=s,m,i,l
        require(key not in index,'duplicate')
        index[key]=row
        require(draws.setdefault(s,row['sources'])==row['sources'],'split drift')
        if i==1:
            sig=(row['before'],row['initial'],row['input_hash'])
            require(starts.setdefault((s,l),sig)==sig,'different start')
    for s in SEEDS:
        require(list(map(int,draws[s].split('|')))==list(range(20261211+4*(s-27601),20261215+4*(s-27601))),'split drift')
    require(set(index)=={(s,m,i,l) for s in SEEDS for m in MODES for i in range(1,9) for l in LAYERS},'missing trajectory')
    trajectories=[]
    budget=defaultdict(list)
    for s in SEEDS:
        for m in MODES:
            prev=None
            for i in range(1,9):
                pair=[index[s,m,i,l] for l in LAYERS]
                x=pair[0]
                for k in ('before','after','nll','initial'):
                    require(x[k]==pair[1][k],k)
                require(prev is None or x['before']==prev,'broken chain')
                prev=x['after']
                nll=float(x['nll'])
                ref=float(index[s,'flat',i,LAYERS[0]]['nll'])
                errors=[int(a['sse']) for a in pair]
                require(min(errors)>=0 and math.isfinite(nll),'invalid measurement')
                record=dict(seed=s,mode=m,round=i,nll=nll,ppl=math.exp(nll),delta_nll=nll-ref,
                            delta_ppl_pct=100*math.expm1(nll-ref),exact_pass=int(max(errors)<=TAU),
                            max_error=math.sqrt(max(errors))/(16*65536**2),
                            drift=math.sqrt(sum(int(a['drift_sq']) for a in pair))/65536**2)
                for policy in POLICIES if m.startswith('mid') else ('direct',):
                    checks=[]
                    for a,e in zip(pair,errors):
                        if policy=='direct':
                            ok,util=e<=TAU,math.sqrt(e)/R
                            slack=1
                        else:
                            nodes=list(map(int,a['node_sse'].split('|')))
                            upper=sum(radii(nodes))
                            require(upper**2>=e,'invalid triangle bound')
                            ok,util=decision(nodes,policy)
                            slack=upper/math.sqrt(e) if e else None
                        require(not ok or e<=TAU,'false accept')
                        budget[m,policy].append((s,i,e<=TAU,ok,util,slack))
                        checks.append(ok)
                    record[policy]=int(all(checks))
                trajectories.append(record)
    outcomes=[]
    for (m,p),items in budget.items():
        feasible=sum(x[2] for x in items)
        reject=sum(x[2] and not x[3] for x in items)
        prefixes=[min([i-1 for seed,i,_,ok,_,_ in items if seed==s and not ok]+[8]) for s in SEEDS]
        active=[t for t in items if t[1]<=prefixes[t[0]-SEEDS.start]+1]
        outcomes.append(dict(mode=m,policy=p,layer_trials=len(items),feasible=feasible,
                             active_trials=len(active),active_false_reject=sum(t[2] and not t[3] for t in active),
                             budget_bits=5*int(p).bit_length() if p.isdigit() else '',
                             radius_bin_width=R//int(p) if p.isdigit() else '',
                             false_reject=reject,frr_pct=round(100*reject/feasible,4) if feasible else '',
                             complete=sum(x==8 for x in prefixes),prefixes='|'.join(map(str,prefixes)),
                             utilization=round(mean(x[4] for x in items),6),
                             median_slack=round(median(x[5] for x in items if x[5] is not None),5)))
    quality=[]
    for m in MODES:
        last=[x for x in trajectories if x['mode']==m and x['round']==8]
        quality.append(dict(mode=m,nll=mean(x['nll'] for x in last),ppl=mean(x['ppl'] for x in last),
                            delta_nll=mean(x['delta_nll'] for x in last),delta_ppl_pct=mean(x['delta_ppl_pct'] for x in last),
                            worst_delta_nll=max(x['delta_nll'] for x in last),
                            mean_drift=mean(x['drift'] for x in last)))
    return trajectories,outcomes,quality


def gates(outcomes,quality):
    for row in quality:
        m=row['mode']
        if not m.startswith('mid'):
            continue
        policy,=[o for o in outcomes if o['mode']==m and o['policy']=='64']
        quality_ok=row['delta_nll']<=.01 and row['delta_ppl_pct']<=1
        accepted=policy['complete']==3 and policy['false_reject']<=.02*policy['feasible']
        yield dict(mode=m,quality_pass=int(quality_ok),grid64_pass=int(accepted),
                   eligible=int(quality_ok and accepted))


if __name__=='__main__':
    if len(sys.argv)>2:
        if sys.argv[2]!='confirmation':
            raise ValueError('unknown panel')
        HERE=HERE/'confirmation'
        HERE.mkdir(exist_ok=True)
    from_log=len(sys.argv)>1 and sys.argv[1]!='-'
    rows=list(extract(Path(sys.argv[1]))) if from_log else read('layers.csv')
    trajectories,outcomes,quality=analyze(rows)
    if from_log:
        write('layers.csv',rows)
    cols=list(dict.fromkeys(k for r in trajectories for k in r))
    write('rounds.csv',[{k:r.get(k,'') for k in cols} for r in trajectories])
    write('budgets.csv',outcomes)
    write('quality.csv',quality)
    write('gates.csv',list(gates(outcomes,quality)))
    print((HERE/'quality.csv').read_text())
