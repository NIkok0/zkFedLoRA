"""Audit log continuity and summarize paired seed totals. No prover required."""
from pathlib import Path
from hashlib import sha256
from statistics import median
import csv
import json
import sys


def digest(parts):
    return sha256(json.dumps(parts,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open('w') as f:
        w = csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(folder):
    if not __debug__:
        raise RuntimeError('assertions must be enabled')
    rows = read(folder/'proofs.csv')
    keys = read(folder/'setup.csv')
    vk = {r['vk']:r for r in keys}
    assert len(rows)==72 and len({r['proof'] for r in rows})==72
    assert set(vk)=={r['vk'] for r in rows} and len(vk)==len(keys)
    paired,summary = [],[]
    for policy in ('fixed9','dual','svd'):
        group = [r for r in rows if r['policy']==policy]
        assert len(group)==24
        for seed in [34102,34107,34108]:
            chain = [r for r in group if int(r['seed'])==seed]
            assert len(chain)==8
            start,head = None,'genesis'
            ranks = dict.fromkeys(('out_proj','v_proj'),9 if policy=='fixed9' else 8)
            for j,r in enumerate(chain):
                n,k = j//2+1,('out_proj','v_proj')[j%2]
                num = 4 if n%2 else 11
                ri,ro = int(r['ri']),int(r['ro'])
                assert (int(r['round']),r['layer'],int(r['clients']))==(n,k,num)
                assert ri==ranks[k] and ro in {'dual':[8,9],'svd':[8,9,10],'fixed9':[9]}[policy]
                ranks[k] = ro
                if j%2:
                    assert all(r[x]==chain[j-1][x] for x in ('start','end','binding'))
                    start = r['end']
                elif start is not None:
                    assert r['start']==start
                info = vk[r['vk']]
                assert all(info[f]==r[f] for f in ('mode','constraints','domain','clients'))
                assert (info['rank'],info['out'])==(r['ri'],r['ro'])
                assert r['mode']==('shared' if num==4 else 'dense')
                assert all(0<=float(r[f])<=.002 for f in ('param','act'))
                assert all(float(r[f])>0 for f in ('gen','verify','size','public_bytes'))
                state = digest(['variable-v1',seed,policy,n,k,num,ri,ro,r['binding'],r['mode'],r['vk'],r['commit'],head])
                assert r['state']==state
                head = digest([state,r['proof']])
            paired.append(dict(policy=policy,seed=seed,proofs=len(chain),
                constraints=sum(int(r['constraints']) for r in chain),
                prove_s=sum(float(r['gen']) for r in chain)/1000,
                verify_ms=sum(float(r['verify']) for r in chain),
                v_ranks='/'.join(r['ro'] for r in chain[1::2]),head=head))
        shapes = {r['vk'] for r in group}
        summary.append(dict(policy=policy,proofs=len(group),shapes=len(shapes),
            constraints=sum(int(r['constraints']) for r in group),
            peak_constraints=max(int(r['constraints']) for r in group),
            prove_s=sum(float(r['gen']) for r in group)/1000,
            median_prove_ms=median(float(r['gen']) for r in group),
            verify_ms=sum(float(r['verify']) for r in group),
            median_verify_ms=median(float(r['verify']) for r in group),
            setup_s=sum(float(vk[key]['setup']) for key in sorted(shapes)),
            compile_s=sum(float(vk[key]['compile']) for key in sorted(shapes)),
            proof_bytes=sum(int(r['size']) for r in group),
            public_bytes=sum(int(r['public_bytes']) for r in group)))
    save(folder/'paired.csv',paired)
    save(folder/'summary.csv',summary)
    print((folder/'summary.csv').read_text())


if __name__=='__main__':
    report(Path(sys.argv[1]))
