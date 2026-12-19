"""Paired standalone proofs linked by locally reconstructed round receipts."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import mkdtemp
from time import perf_counter
import numpy as np
from closed_loop import LAYERS
from constrained import BASE
from frontier_stats import read
from joint_proof import command,pad,BOUND
from menu_inputs import PRIMARY,EXTRA

MODES = ('adaptive','fixed8')
FIELDS = ('seed round layer mode input_rank output_rank capacity round_state start end '
          'prove_ms verify_ms total_ms proof_bytes vk_sha256 proof_sha256').split()


def select(mode,r,o):
    if mode not in MODES or not (4<=r<=8 and 4<=o<=8):
        raise ValueError((mode,r,o))
    return 8 if mode=='fixed8' else next(i for i in (4,5,6,8) if i>=max(r,o))


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def write(path,obj):
    path.write_text(json.dumps(obj,separators=(',',':')))
    return path


def state(adapters):
    h = sha256()
    for k in LAYERS:
        for part in ('b','a'):
            h.update(np.asarray(adapters[k][part],dtype='<i8').tobytes())
    return h.hexdigest()[:32]


def rank(a):
    r = len(a['a'])//64
    if set(a)!=set('ab') or any(len(x)!=64*r or any(type(i)!=int or not -2**31<=i<2**31 for i in x)
                                for x in a.values()):
        raise ValueError('invalid adapter')
    return r


def rounds(data,seed):
    history = read(BASE)[seed,'aware']
    previous = None
    if not (data/f'{seed}.matched').exists():
        raise ValueError('unmatched seed')
    for n,row in enumerate(history,1):
        cases = {k:json.loads((data/f'{seed}-{n}-{k}.json').read_text()) for k in LAYERS}
        before = {k:c['before'] for k,c in cases.items()}
        after = {k:c['candidate'] for k,c in cases.items()}
        if previous is not None and previous!=before:
            raise ValueError('broken adapter handoff')
        if (state(before),state(after))!=(row['start'],row['end']):
            raise ValueError('state mismatch')
        for k,c in cases.items():
            r,o = rank(before[k]),rank(after[k])
            if any(rank(x)!=r for x in c['clients']) or len(c['clients'])!=4:
                raise ValueError('client rank')
            def product(a):
                return np.array(a['b'],dtype=object).reshape(64,-1)@np.array(a['a'],dtype=object).reshape(-1,64)
            e = 4*product(after[k])-sum(map(product,c['clients']))
            sq = sum(x*x for x in e.flat)
            if sq!=row[k.split('_')[0]+'_sq'] or sq>BOUND:
                raise ValueError('input residual')
        yield n,row,cases
        previous = after


def proof(menu,root,seed,n,k,mode,case,link,check=False):
    start = perf_counter()
    r,o = rank(case['before']),rank(case['candidate'])
    cap = select(mode,r,o)
    tool,keys = menu/f'r{cap}',menu/f'k{cap}'
    vk = keys/'vk.bin'
    pin = sha256(vk.read_bytes()).hexdigest()
    token = digest(['zkfed-menu-v1',seed,n,k,mode,r,o,cap,pin,link])
    folder = root/f'{seed}-{n}-{k}-{mode}'
    folder.mkdir(mode=0o700,exist_ok=check)
    d = Path(mkdtemp(dir=folder,prefix='check-')) if check else folder
    d.mkdir(mode=0o700,exist_ok=True)
    base = write(d/'base.json',[0]*4096)
    clients = [pad(a,cap) for a in case['clients']]
    output = pad(case['candidate'],cap)
    candidate = write(d/'candidate.json',output)
    accepted = []
    for i,a in zip((7,9,11,13),clients,strict=True):
        _,log = command(tool,'projection-round-bindings',base,write(d/f'{i}.json',a))
        accepted.append(dict(client_id=i,adapter_digest=json.loads(log.splitlines()[-1])['initial_adapter']))
    receipt = write(d/'receipt.json',dict(accepted=accepted,state_digest=token))
    plan,p = d/'plan.json',folder/'proof.bin'
    command(tool,'plan-aggregation-error',receipt,candidate,1,1,1,1,BOUND,plan)
    prove = 0
    if not check:
        witness = write(d/'witness.json',dict(clients=clients,candidate=output))
        prove,_ = command(tool,'prove-aggregation-error',keys,plan,witness,p)
    verify,log = command(tool,'verify-aggregation-error',vk,receipt,plan,candidate,p)
    if 'ACCEPT AGGREGATION ERROR' not in log:
        raise ValueError(log)
    return [r,o,cap,token,prove,verify,(perf_counter()-start)*1000,p.stat().st_size,pin,
            sha256(p.read_bytes()).hexdigest()]


def run(menu,data,root,check=False):
    if not check:
        root.mkdir(mode=0o700)
    with (root/'menu.csv').open('r' if check else 'x',newline='') as f:
        if check:
            reader = csv.reader(f)
            if next(reader)!=FIELDS:
                raise ValueError('header')
        else:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow(FIELDS)
        for seed in (PRIMARY,EXTRA):
            prev = dict.fromkeys(MODES,'genesis')
            seen = set()
            for n,row,cases in rounds(data,seed):
                for j,k in enumerate(LAYERS):
                    c = cases[k]
                    shape = rank(c['before']),rank(c['candidate'])
                    if seed==EXTRA:
                        if shape not in ((4,4),(5,4)) or shape in seen:
                            continue
                        seen.add(shape)
                    for mode in MODES[::(-1 if (n+j)%2 else 1)]:
                        link = digest([prev[mode],cases])
                        r,o,cap,token,*metrics = proof(menu,root,seed,n,k,mode,c,link,check)
                        record = [seed,n,k,mode,r,o,cap,token,row['start'],row['end'],*metrics]
                        if check:
                            old = next(reader)
                            if old[:10]+old[13:]!=list(map(str,record[:10]+record[13:])):
                                raise ValueError('archive mismatch')
                        else:
                            writer.writerow(record)
                            f.flush()
                            print(*record[:7],*metrics[:2],flush=True)
                        prev[mode] = digest([token,metrics[-1]])
            if seed==EXTRA and len(seen)!=2:
                raise ValueError('missing transitions')
        if check and next(reader,None) is not None:
            raise ValueError('trailing records')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]),check=sys.argv[4:]==['--check'])
