"""Resume from trusted, complete four-round measurement records only."""
import csv
import io
import json
import os
import sys
from hashlib import sha256
from pathlib import Path

from report import digest, report, save


def validate(record, seed, policy, signature):
    if not __debug__:
        raise RuntimeError('enable checkpoint checks')
    assert record['signature']==signature
    rows, keys = record['rows'], record['keys']
    assert len(rows)==8 and len({r['proof'] for r in rows})==8
    assert set(keys)=={r['vk'] for r in rows}
    head='genesis'
    ranks=dict.fromkeys(('out_proj','v_proj'),9 if policy=='fixed9' else 8)
    for i,r in enumerate(rows):
        n,k=i//2+1,('out_proj','v_proj')[i%2]
        num=4 if n%2 else 11
        assert (int(r['seed']),r['policy'],int(r['round']),r['layer'],int(r['clients']))==(seed,policy,n,k,num)
        ri,ro=int(r['ri']),int(r['ro'])
        assert ri==ranks[k] and ro in {'fixed9':[9],'dual':[8,9],'svd':[8,9,10]}[policy]
        ranks[k]=ro
        if i%2:
            assert all(r[f]==rows[i-1][f] for f in ('start','end','binding'))
        elif i:
            assert r['start']==rows[i-1]['end']
        key=keys[r['vk']]
        assert key['vk']==r['vk'] and (key['clients'],key['rank'],key['out'])==(num,ri,ro)
        assert all(str(key[f])==r[f] for f in ('mode','domain','constraints'))
        assert r['mode']==('shared' if num==4 else 'dense')
        assert all(0<=float(r[f])<=.002 for f in ('act','param'))
        assert all(float(r[f])>0 for f in ('gen','verify','size','public_bytes'))
        state=digest(['variable-v1',seed,policy,n,k,num,ri,ro,r['binding'],r['mode'],r['vk'],r['commit'],head])
        assert state==r['state']
        head=digest([state,r['proof']])


def run():
    import bench
    from pool import Pool
    folder=Path(sys.argv[3])
    folder.mkdir(exist_ok=True,mode=0o700)
    paths=[Path(__file__).with_name(f+'.py') for f in ('bench','build','pool','resume')]
    signature=digest([bench.config,bench.env]+[sha256(p.read_bytes()).hexdigest() for p in paths])
    jobs=[(v['slot'],s) for v in bench.config['entries'] for s in v['failed']]
    records=[]
    workers=Pool(sys.argv[2])
    try:
        for j,(slot,seed) in enumerate(jobs):
            for policy in bench.POLICIES[j:]+bench.POLICIES[:j]:
                target=folder/f'p323-{seed}-{policy}.json'
                if target.exists():
                    obj=json.loads(target.read_text())
                    if digest(obj['record'])!=obj['checksum']:
                        raise ValueError('checkpoint checksum mismatch')
                    record=obj['record']
                    validate(record,seed,policy,signature)
                    print('resumed',target,flush=True)
                else:
                    buf=io.StringIO()
                    bench.chain(workers,slot,seed,policy,csv.writer(buf),buf)
                    rows=list(csv.DictReader(io.StringIO(buf.getvalue()),fieldnames=bench.FIELDS))
                    used={r['vk'] for r in rows}
                    keys={v['vk']:dict(v,clients=n) for (n,_,_),v in workers.records.items() if v['vk'] in used}
                    record=dict(signature=signature,rows=rows,keys=keys)
                    validate(record,seed,policy,signature)
                    temp=target.with_suffix('.tmp')
                    with temp.open('w') as f:
                        json.dump(dict(record=record,checksum=digest(record)),f)
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(temp,target)
                    print('checkpoint',target,flush=True)
                records.append(record)
    finally:
        workers.close()
    save(folder/'proofs.csv',[r for obj in records for r in obj['rows']])
    save(folder/'setup.csv',list({k:v for obj in records for k,v in obj['keys'].items()}.values()))
    report(folder)


if __name__=='__main__':
    run()
