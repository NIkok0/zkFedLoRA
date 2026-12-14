"""Two-level aggregation. Float64 proposes factors, integer arithmetic checks them."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from generate import inputs, LAYERS
from zkfedlora.tinystories_dynamic_loop import adapter_from_json, joint_nll
from zkfedlora.aggregation_error_bench import TOLERANCE_DENOMINATOR, CONFIG, quantized_factors

HERE = Path(__file__).resolve().parent
D = 64
S = CONFIG.scale


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(name, rows):
    with (HERE/name).open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def product(obj):
    # Dataset-specific guard for all int64 products, sums and differences.
    # At most 64 clients, rank <= 16, and two sums per difference.
    require(len(obj['a'])==len(obj['b']) and 0<len(obj['a'])<=D*16,'shape')
    for vals in (obj['a'],obj['b']):
        require(all(type(x) is int and abs(x)<2**25 for x in vals),'unsafe factor')
    return np.array(obj['b'],dtype=np.int64).reshape(D,-1) @ np.array(obj['a'],dtype=np.int64).reshape(-1,D)


def compress(total, weight, rank):
    u,s,v = np.linalg.svd(total.astype(float)/(weight*S*S),full_matrices=False)
    h = np.sqrt(s[:rank])
    return quantized_factors(u[:,:rank]*h,h[:,None]*v[:rank])


def squared(x):
    # Squared sums can exceed signed 64 bits even when entries fit.
    return sum(v*v for v in x.ravel().tolist())


def bound(errors):
    # Integer ceiling of every norm gives a conservative certificate.
    return sum(math.isqrt(e-1)+1 if e else 0 for e in errors)**2


def evaluate(xs, group, mid, out, fixed=None):
    n = len(xs)
    require(2<=n<=64 and n%group==0 and 2<=group<=n//2,'invalid group')
    total = sum(xs)
    approx = np.zeros_like(total)
    local = []
    for i in range(0,n,group):
        part = sum(xs[i:i+group])
        recon = group*product(compress(part,group,mid))
        approx += recon
        local.append(squared(part-recon))
    candidate = fixed if fixed is not None else compress(approx,n,out)
    target = n*product(candidate)
    top = squared(approx-target)
    exact = squared(total-target)
    upper = bound([*local,top])
    require(exact<=upper,'invalid certificate')
    threshold = (n*S*S)**2//TOLERANCE_DENOMINATOR**2
    return candidate,dict(threshold=threshold,local_sse='|'.join(map(str,local)),top_sse=top,
                          exact_sse=exact,bound_sse=upper,feasible=int(exact<=threshold),
                          certified=int(upper<=threshold),false_reject=int(exact<=threshold<upper))


def archive(root):
    rows, checks = [], []
    refs = read(HERE.parent/'block_gram/archive.csv')
    scores = read(HERE.parent/'tinystories_compact_chain/zk.csv')
    for ref in refs:
        i = int(ref['round'])
        name = ref['projection']
        path = root/'p24'/name/f'round-{i}'
        raw = (path/'aggregation-plan.json').read_bytes()
        require(hashlib.sha256(raw).hexdigest()==ref['plan_sha256'],'plan mismatch')
        plan = json.loads(raw)
        witness = json.loads((path/'upper.json').read_bytes())
        fixed = witness['candidate']
        require(fixed==json.loads((path/'candidate.json').read_bytes()),'candidate mismatch')
        require([x['weight'] for x in plan['clients']]==[1]*4,'weights')
        xs = [product(x) for x in witness['clients']]
        r,out = int(ref['rank']),int(ref['output_rank'])
        sse = squared(sum(xs)-4*product(fixed))
        require(sse==int(scores[i-1][name.split('_')[0]+'_sse']),'archived SSE mismatch')
        for partner in (1,2,3):
            order = [0,partner]+[k for k in (1,2,3) if k!=partner]
            for mid in (r,r+1,2*r):
                for kind in ('fixed','recomputed'):
                    obj,stats = evaluate([xs[k] for k in order],2,mid,out,fixed if kind=='fixed' else None)
                    require(stats['threshold']==int(plan['max_squared_residual']),'budget changed')
                    rows.append(dict(round=i,layer=name,partner=partner,rank=r,mid=mid,out=out,
                                     kind=kind,flat_sse=sse,**stats))
                    if partner==1 and mid==r:
                        checks.append((i,name,kind,obj))
    return rows, checks


def scale(work):
    rows,checks,manifest = [],[],[]
    for seed in range(27500,27506):
        raw = (work/f'{seed}.json').read_bytes()
        manifest.append(dict(seed=seed,sha256=hashlib.sha256(raw).hexdigest()))
        cohort = json.loads(raw)
        for name in LAYERS:
            pool = [product(x) for x in cohort[name]]
            require(len(pool)==64,'incomplete cohort')
            out = 5 if name=='v_proj' else 4
            for n in (8,16,32,64):
                xs = pool[:n]
                total = sum(xs)
                flat = compress(total,n,out)
                flat_sse = squared(total-n*product(flat))
                checks.append((seed,n,name,'flat',flat))
                for g in (2,4,8,16):
                    if 2*g>n:
                        continue
                    for mid in (4,5,8):
                        obj,stats = evaluate(xs,g,mid,out)
                        rows.append(dict(seed=seed,layer=name,n=n,group=g,mid=mid,out=out,
                                         flat_sse=flat_sse,flat_pass=int(flat_sse<=stats['threshold']),**stats))
                        if g==(4 if n<=16 else 8) and mid in (4,5):
                            checks.append((seed,n,name,f'mid{mid}',obj))
    return rows,checks,manifest


def quality(root,arch,one):
    cache = {}
    def loss(items):
        rank = len(items['v_proj']['a'])//D
        if rank not in cache:
            cache[rank] = inputs(root,rank)
        model,proj,_,_,heldout,_ = cache[rank]
        return joint_nll(model,proj,{k:adapter_from_json(v,rank=len(v['a'])//D) for k,v in items.items()},heldout)
    scores = read(HERE.parent/'tinystories_compact_chain/zk.csv')
    rows = []
    for i in range(1,9):
        def obj(kind):
            return {k:x for j,k,m,x in arch if i==j and kind==m}
        base = loss(obj('fixed'))
        require(abs(base-float(scores[i-1]['heldout_nll']))<1e-5,'heldout replay changed')
        test = loss(obj('recomputed'))
        rows.append(dict(source='archive',id=i,n=4,group=2,mode='mid-input',flat_nll=base,nll=test,delta=test-base))
    for seed in range(27500,27506):
        for n in (8,16,32,64):
            def variant(kind):
                return {k:x for j,c,k,m,x in one if (j,c,m)==(seed,n,kind)}
            base = loss(variant('flat'))
            for mode in ('mid4','mid5'):
                test = loss(variant(mode))
                rows.append(dict(source='cohort',id=seed,n=n,group=4 if n<=16 else 8,
                                 mode=mode,flat_nll=base,nll=test,delta=test-base))
    return rows


if __name__=='__main__':
    root,work = map(Path,sys.argv[1:])
    a,b = archive(root)
    save('archive.csv',a)
    x,y,m = scale(work)
    save('cohorts.csv',x)
    save('manifest.csv',m)
    save('quality.csv',quality(root,b,y))
