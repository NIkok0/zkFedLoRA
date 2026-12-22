"""Audit logged gate decisions and cross-policy trajectory identity, not raw proof replay."""
from math import exp,isfinite
from pathlib import Path
from statistics import median
import sys

from cost import BASE,records,save,structure
from live import (LAYERS,POLICIES,RANK,SCHEDULE,SEED,SHAPES,digest,select,token)

SUMMARY = ('policy proofs dense shared prove_s verify_s gate_s wall_s proof_bytes public_bytes '
           'initial_nll final_nll final_ppl exact_final_nll final_kl').split()


def unique(rows,fields):
    if len({tuple(r[k] for k in fields) for r in rows})!=1:
        raise ValueError('inconsistent '+str(fields))


def valid_hash(value):
    return len(value)==64 and len(bytes.fromhex(value))==32


def audit(rounds,proofs,runs,*,seed=SEED,order=POLICIES):
    plan = {int(r['clients']):r for r in records(BASE/'live_plan.csv')}
    table = structure(records(BASE/'live_features.csv'),SHAPES)
    nr = len(SCHEDULE)
    if (len(rounds)!=nr*len(POLICIES) or len(proofs)!=len(rounds)*len(LAYERS)
        or [r['policy'] for r in runs]!=list(order)):
        raise ValueError('missing rows')
    unique(runs,['shared_setup_s'])
    for j in range(nr):
        unique(rounds[j::nr],['inputs','start','end','nll_initial','nll','nll_exact','kl'])
        for i in range(len(LAYERS)):
            unique(proofs[j*len(LAYERS)+i::nr*len(LAYERS)],['commit','inputs','public_bytes'])
    summary,seen,pins = [],set(),{}
    for run in runs:
        policy = run['policy']
        rs = [r for r in rounds if r['policy']==policy]
        ps = [p for p in proofs if p['policy']==policy]
        unique(rs,['nll_initial'])
        if len(ps)!=nr*len(LAYERS):
            raise ValueError('incomplete proof panel')
        head,last = 'genesis',None
        for n,(r,count) in enumerate(zip(rs,SCHEDULE,strict=True),1):
            if ((int(r['round']),int(r['clients']))!=(n,count) or
                (last is not None and r['start']!=last) or not valid_hash(r['inputs']) or
                not all(isfinite(float(r[k])) for k in ('nll_initial','nll','nll_exact','kl'))):
                raise ValueError('invalid round')
            last = r['end']
            mode = select(plan,policy,count)
            for i,k in enumerate(LAYERS):
                p = ps[(n-1)*len(LAYERS)+i]
                pin = pins.setdefault((count,mode),p['vk'])
                v = table[(64,RANK,count),mode]
                if (p['layer']!=k or p['mode']!=mode or p['inputs']!=r['inputs'] or
                    p['round']!=r['round'] or p['clients']!=r['clients'] or p['vk']!=pin or
                    any(int(p[f])!=v[f] for f in ('constraints','domain')) or
                    any(not valid_hash(p[f]) for f in ('commit','vk','proof','state')) or
                    not all(0<float(p[f])<float('inf') for f in ('gen','verify','public_bytes')) or
                    int(p['size'])!=196 or p['proof'] in seen):
                    raise ValueError('invalid receipt')
                seen.add(p['proof'])
                expected = token(policy,n,count,k,r['inputs'],mode,pin,p['commit'],head,seed)
                if p['state']!=expected:
                    raise ValueError('broken proof link')
                head = digest([expected,p['proof']])
        if head!=run['head'] or int(run['rounds'])!=nr:
            raise ValueError('wrong chain head')
        gen,verify = [sum(float(p[k]) for p in ps)/1000 for k in ('gen','verify')]
        gate = sum(float(r['gate_ms']) for r in rs)/1000
        wall = float(run['wall_s'])
        if not gen+verify<=gate<=wall<float('inf'):
            raise ValueError('invalid time totals')
        sizes = [sum(int(p[k]) for p in ps) for k in ('size','public_bytes')]
        d = sum(p['mode']=='dense' for p in ps)
        nll = float(rs[-1]['nll'])
        summary.append((policy,len(ps),d,len(ps)-d,gen,verify,gate,wall,*sizes,
                        float(rs[0]['nll_initial']),nll,exp(nll),float(rs[-1]['nll_exact']),float(rs[-1]['kl'])))
    if len(set(pins.values()))!=len(SHAPES)*2:
        raise ValueError('missing or reused key')
    return summary


def load(folder):
    return [records(folder/f'live_{k}.csv') for k in ('rounds','proofs','runs')]


MATCH = 'round layer dense_n shared_n dense_ms shared_ms fft_ms gated_ms'.split()


def matched(proofs):
    """Secondary sensitivity replay on audited inputs, one median per path per layer."""
    for n in range(1,len(SCHEDULE)+1):
        for k in LAYERS:
            block = [p for p in proofs if int(p['round'])==n and p['layer']==k]
            unique(block,['inputs','commit'])
            chosen = {p['policy']:p['mode'] for p in block}
            arms = {m:[float(p['gen']) for p in block if p['mode']==m] for m in ('dense','shared')}
            med = {m:median(a) for m,a in arms.items()}
            yield (n,k,len(arms['dense']),len(arms['shared']),med['dense'],med['shared'],
                   med[chosen['fft']],med[chosen['gated']])


if __name__=='__main__':
    folder = Path(sys.argv[1])
    data = load(folder)
    save(folder,'live_summary.csv',SUMMARY,audit(*data))
    save(folder,'live_matched.csv',MATCH,matched(data[1]))
