"""Train at each client's native rank and export canonical width-eight witnesses."""
import math
import sys
from pathlib import Path

import numpy as np

from chain import STEP, TAU, digest, require, write
from generate import inputs, joint_initial, joint_terminals, encoded, LAYERS
from numeric import product, squared, compress
from zkfedlora.tinystories_dynamic_loop import adapter_from_json, joint_nll

from profiles import HETERO as CASES, PROFILES, SEEDS

RANKS = (2,4,5,8)


def pad(x,r):
    a = np.array(x['a']).reshape(r,64)
    b = np.array(x['b']).reshape(64,r)
    y = dict(a=np.pad(a,((0,8-r),(0,0))).flatten().tolist(),
             b=np.pad(b,((0,0),(0,8-r))).flatten().tolist())
    require(np.array_equal(product(y),product(x)),'padding')
    return y


def aggregate(xs,r):
    sums = [sum(map(product,xs[j:j+4])) for j in range(0,16,4)]
    mid = [compress(x,4,r) for x in sums]
    approx = 4*sum(map(product,mid))
    final = compress(approx,16,r)
    errors = [squared(x-4*product(y)) for x,y in zip(sums,mid)]
    errors.append(squared(approx-16*product(final)))
    radii = [((math.isqrt(e-1)//STEP+1)*STEP) if e else 0 for e in errors]
    return mid,final,radii,squared(sum(sums)-16*product(final))


def replay(root,work,cases=CASES,*,seed=27602,select=None,budget=19):
    cache = {r:inputs(root,r) for r in RANKS}
    model,proj,bases,draws,held,_ = cache[4]
    keys = sorted(draws)[4:8]
    draw_hash = digest([draws[k] for k in keys])
    require(all(digest([v[3][k] for k in keys])==draw_hash for v in cache.values()),'draws')
    initial = joint_initial(seed,proj)
    warm = [joint_terminals(model,proj,bases,initial,draws[k],1) for k in keys]
    common = {name:aggregate([encoded(a) for t in warm for a in t[name]],
                            8 if name=='v_proj' else 4)[1] for name in LAYERS}
    for case in cases:
        folder = work/case
        folder.mkdir()
        state = common
        total = 0
        for number in range(2,5):
            if select is None:
                policy = case if len(case)==4 else case[4*(number-2):4*(number-1)]
                require(len(case) in (4,12),"policy length")
                policies = [policy]*4
            else:
                policies = select(case,seed,number,state,cache[8],keys)
                with (folder/'schedule.txt').open('a') as f:
                    print(*policies,file=f)
            require(len(policies)==4,"group count")
            groups = [list(map(int,p)) for p in policies]
            for ranks in groups:
                require(len(ranks)==4 and set(ranks)<=set(RANKS),"policy")
                if select or len(case)==12:
                    require(budget is None or sum(ranks)==budget,"rank budget")
            if select or len(case)==12:
                print("allocation",case,number,*(policies if select else policies[:1]),flush=True)
            before = digest(state)
            local = {r:{'v_proj':adapter_from_json(compress(product(state['v_proj']),1,r)
                      if r!=8 else state['v_proj'],rank=r),
                      'out_proj':adapter_from_json(state['out_proj'],rank=4)} for r in set().union(*groups)}
            xs = {name:[] for name in LAYERS}
            for k,ranks in zip(keys,groups,strict=True):
                # Independent local updates allow selecting the matching client
                # from each native-rank batch without mixing gradients.
                batches = {r:joint_terminals(*cache[r][:3],local[r],draws[k],number)
                           for r in sorted(set(ranks))}
                for name in LAYERS:
                    for j,r in enumerate(ranks):
                        x = encoded(batches[r][name][j])
                        xs[name].append(pad(x,r) if name=='v_proj' else x)
            mid,final,radii,exact = aggregate(xs['v_proj'],8)
            require(exact<=sum(radii)**2<=TAU,'round budget')
            total += sum(radii)
            for i,candidate in enumerate(mid+[final]):
                node = f'{number}-v_proj-{i}'
                clients = mid if i==4 else xs['v_proj'][i*4:i*4+4]
                tag = sum(RANKS.index(r)<<(2*j) for j,r in enumerate(groups[i] if i!=4 else [8]*4))
                h = digest(['hetero2105',seed,draw_hash,case,node,before,xs,mid,final,radii])
                write(folder/f'{node}.meta',dict(radius=radii[i],context=h[:30]+f'{tag:02x}'+h[32:]))
                write(folder/f'{node}.private',dict(clients=clients,candidate=candidate))
                write(folder/f'start-{number}-{i}.private',state['v_proj'])
            state = dict(v_proj=final,out_proj=aggregate(xs['out_proj'],4)[1])
            print('round',case,number,draw_hash,before,digest(state),sum(radii),exact,flush=True)
        require(total<=3*math.isqrt(TAU)//2,'chain budget')
        loss = joint_nll(*cache[8][:2],{k:adapter_from_json(v,rank=8 if k=='v_proj' else 4)
                                       for k,v in state.items()},held)
        print('result',case,total,loss,flush=True)


def schedule(case, seed, number, state, batch, keys):
    offset = 4 * (number - 2)
    return [case if len(case) == 4 else case[offset:offset+4]] * len(keys)


def run(profile, root, work, seed=27602):
    cases = PROFILES[profile].cases
    if profile == 'generalize':
        for seed, case in zip(SEEDS, cases, strict=True):
            print('seed', seed, case, flush=True)
            replay(root, work, (case,), seed=seed, select=schedule, budget=None)
    elif profile == 'ablation':
        from ablation_replay import ALL, selector
        replay(root, work, ALL, seed=seed, select=selector())
    elif profile == 'adaptive':
        from adaptive_replay import select
        replay(root, work, cases, seed=seed, select=select)
    elif profile in ('bucket', 'open') or cases == PROFILES['range'].cases:
        replay(root, work, cases, select=schedule, budget=None)
    else:
        replay(root, work, cases)


if __name__ == '__main__':
    if len(sys.argv) == 3:
        replay(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), *map(int, sys.argv[4:]))
