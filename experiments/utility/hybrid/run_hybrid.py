"""P3.2.25: single and two-capacity aggregation with per-round recovery."""
from pathlib import Path
import json
import os
import secrets
import sys
from time import perf_counter

from report import digest
from plan import capacity, BASE
from paired import read as baseline


def route(policy,arm,num,ri,ro):
    high=CAP[policy]
    r=dict(policy=policy,clients=num,ri=ri,ro=ro)
    return capacity(r,11 if arm=='hybrid' else 0,high-1)

CAP = {'dual': 9, 'svd': 10}
SEEDS = (34102, 34107, 34108)
LAYERS = ('out_proj', 'v_proj')
ARMS = ('single', 'hybrid')
VERSION = 'hybrid-v1'


def pad(f, r, cap):
    if not 8 <= r <= cap <= 10 or len(f['a']) != 64*r or len(f['b']) != 64*r:
        raise ValueError('invalid active rank')
    a = f['a'] + [0]*(64*(cap-r))
    b = []
    for j in range(64):
        b.extend(f['b'][j*r:(j+1)*r]+[0]*(cap-r))
    return dict(a=a,b=b)


def token(row, head):
    return digest([VERSION, *[row[k] for k in
        'seed policy arm round layer clients ri ro ci co binding wire mode vk commit'.split()],head])


def commit_file(path, data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(dict(data=data, checksum=digest(data)),f,sort_keys=True,indent=1)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def read(path):
    obj = json.loads(path.read_text())
    if digest(obj['data']) != obj['checksum']:
        raise ValueError('damaged checkpoint')
    return obj['data']


def order(seed,policy,n,k):
    flip = (SEEDS.index(seed)+list(CAP).index(policy)+n+LAYERS.index(k))%2
    return ARMS[::-1] if flip else ARMS


def check(rows, seed, policy, n, prev, heads):
    assert len(rows)==4
    heads = heads.copy()
    for i,r in enumerate(rows):
        k = LAYERS[i//2]
        arm = order(seed,policy,n,k)[i%2]
        num = (4,11,4,11)[n-1]
        assert (r['seed'],r['policy'],r['round'],r['layer'],r['arm'],r['clients'])==(seed,policy,n,k,arm,num)
        assert r['mode']==('shared' if num==4 else 'dense')
        if prev:
            assert r['start']==prev['end']
        assert all(r[f]==rows[0][f] for f in ('start','end','binding'))
        if i%2:
            assert all(r[f]==rows[i-1][f] for f in ('ri','ro','param','act','commit'))
        assert 8<=min(r['ri'],r['ro'])<=max(r['ri'],r['ro'])<=CAP[policy]
        assert r['ci']==r['co']==route(policy,arm,num,r['ri'],r['ro'])
        assert max(r['param'],r['act'])<=.002 and min(r['param'],r['act'])>=0
        assert r['state']==token(r,heads[arm]) and r['ok'] is True
        assert min(r['gen'],r['verify'],r['size'],r['public_bytes'],r['constraints'])>0
        heads[arm]=digest([r['state'],r['proof']])
    return heads


def chain(pool, out, seed, slot, policy):
    import bench as b
    for k in LAYERS:
        b.resize(k,8)
    state = b.joint_initial(seed,b.P)
    draws = {i:b.D[str(i)][8*slot:8*slot+8] for i in b.IDS}
    heads = dict.fromkeys(ARMS,'genesis')
    prev = None
    for n,num in enumerate(b.SCHEDULE,1):
        start = b.state_id(state)
        for k in LAYERS:
            b.resize(k,state[k].a.shape[0])
        clients = b.joint_terminals(b.model,b.P,b.bases,state,draws,n,participants=b.IDS[:num])
        exact = {k:b.np.mean(list(map(b.product,v)),axis=0) for k,v in clients.items()}
        b.hidden(b.model,b.P,exact,b.cal)
        pending,cases,errors = {},{},{}
        for k,t in exact.items():
            a = b.P[k].input.flatten(0,1).numpy()
            tail,x = b.quantize(a.T@a/len(a))
            y,p,act = b.choose(policy,clients[k],t,tail,x)
            pending[k] = y
            errors[k] = p,act
            cases[k] = dict(tail=tail,x=x.ravel().tolist(),
                witness=dict(clients=list(map(b.encode,clients[k])),candidate=b.encode(y)))
        end = b.state_id(pending)
        binding = digest([seed,n,b.IDS[:num],start,end,cases])
        path = out/f'{seed}-{policy}-{n}.json'
        reference=baseline(BASE/path.name)
        assert all(r['binding']==binding and r['start']==start and r['end']==end for r in reference)
        resumed = path.exists()
        rows = read(path) if resumed else []
        next_head = heads.copy()
        for j,k in enumerate(LAYERS):
            ri,ro = state[k].a.shape[0],pending[k].a.shape[0]
            case = cases[k]
            opening = dict(salt='00'+secrets.token_hex(31),tail=case['tail'],x=case['x'])
            for pos,arm in enumerate(order(seed,policy,n,k)):
                ci=co=route(policy,arm,num,ri,ro)
                original = case['witness']
                w = dict(
                    clients=[pad(f,ri,ci) for f in original['clients']],
                    candidate=pad(original['candidate'],ro,co))
                row = dict(seed=seed,policy=policy,arm=arm,round=n,layer=k,clients=num,
                    ri=ri,ro=ro,ci=ci,co=co,binding=binding,wire=digest(w),start=start,end=end,
                    param=errors[k][0],act=errors[k][1])
                if resumed:
                    assert all(rows[j*2+pos][key]==v for key,v in row.items())
                    continue
                shape = (num,ci,co)
                status = 'hit' if shape in pool.workers else ('reload' if shape in pool.records else 'new')
                clock = perf_counter()
                info,call,_ = pool.get(*shape)
                acquire = perf_counter()-clock
                row.update(pool.records[shape])
                row.update(cache=status,acquire_s=acquire,commit=call(mode='register',**opening)['commit'])
                st = token(row,next_head[arm])
                reply = call(mode=info['mode'],state=st,expected=row['commit'],witness=w,**opening)
                if not reply['ok'] or reply['state']!=st or reply['vk']!=info['vk']:
                    raise RuntimeError('verification failed')
                row.update(reply)
                next_head[arm]=digest([st,row['proof']])
                rows.append(row)
        heads = check(rows,seed,policy,n,prev,heads)
        if not resumed:
            assert heads==next_head
            commit_file(path,rows)
        prev=rows[0]
        state=pending
        print('resumed' if resumed else 'verified',path,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('checks required')
    import bench
    from pool import Pool
    out=Path(sys.argv[3])
    out.mkdir(parents=True,exist_ok=True)
    for policy in ('svd','dual'):
        pool=Pool(sys.argv[2])
        try:
            for seed in SEEDS:
                slot=next(v['slot'] for v in bench.config['entries'] if seed in v['failed'])
                chain(pool,out,seed,slot,policy)
        finally:
            pool.close()
