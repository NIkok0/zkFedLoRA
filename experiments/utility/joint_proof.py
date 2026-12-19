"""Offline parameter-proof microbenchmark. No training or activation attestations."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from loop_stats import BOUND


def pad(adapter, rank):
    k = len(adapter['a'])//64
    if k > rank or len(adapter['b']) != 64*k:
        raise ValueError('unsupported shape')
    return dict(a=adapter['a']+[0]*((rank-k)*64),
                b=[v for i in range(64) for v in adapter['b'][i*k:(i+1)*k]+[0]*(rank-k)])


def command(*args):
    t = perf_counter()
    result = subprocess.run(list(map(str,args)),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if result.returncode:
        raise RuntimeError(result.stdout[-1200:])
    return (perf_counter()-t)*1000, result.stdout


def bench(data, work, r, o, tool, keys, repeats, *, sample=None, capacity=None):
    case = sample or sorted(data.glob(f'q95-*-{r}-{o}.json'))[0]
    inp = json.loads(case.read_text())
    rank = capacity or max(r,o)
    d = work/f'{r}-{o}'
    d.mkdir(mode=0o700)
    def write(name,obj):
        path = d/(name+'.json')
        path.write_text(json.dumps(obj,separators=(',',':')))
        return path
    base = write('base',[0]*4096)
    clients = [pad(a,rank) for a in inp['clients']]
    output = pad(inp['candidate'],rank)
    candidate = write('candidate',output)
    witness = write('witness',dict(clients=clients,candidate=output))
    accepted = []
    for i,a in zip((7,9,11,13),clients,strict=True):
        _,text = command(tool,'projection-round-bindings',base,write(str(i),a))
        digest = json.loads(text.strip().splitlines()[-1])['initial_adapter']
        accepted.append(dict(client_id=i,adapter_digest=digest))
    # Synthetic public input for the standalone aggregation relation.
    receipt = write('benchmark_inputs',dict(accepted=accepted,state_digest=sha256(case.name.encode()).hexdigest()))
    plan = d/'plan.json'
    command(tool,'plan-aggregation-error',receipt,candidate,1,1,1,1,BOUND,plan)
    vk = keys/'vk.bin'
    verify = [tool,'verify-aggregation-error',vk,receipt,plan]
    for j in range(repeats):
        proof = d/f'{j}.bin'
        prove_ms,_ = command(tool,'prove-aggregation-error',keys,plan,witness,proof)
        verify_ms,log = command(*verify,candidate,proof)
        if 'ACCEPT AGGREGATION ERROR' not in log:
            raise ValueError(log)
        yield (case.stem,r,o,rank,j+1,prove_ms,verify_ms,proof.stat().st_size,sha256(vk.read_bytes()).hexdigest())
    output['a'][0] += 1
    bad = write('modified',output)
    result = subprocess.run([*verify,bad,proof],stderr=subprocess.STDOUT,stdout=subprocess.PIPE,text=True)
    if not result.returncode or 'candidate' not in result.stdout:
        raise ValueError('negative candidate check failed')


if __name__ == '__main__':
    data,work,t4,k4,t8,k8 = map(Path,sys.argv[1:7])
    work.mkdir(mode=0o700)
    with (work/'proof_cost.csv').open('x',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['sample','input_rank','output_rank','circuit_rank','repeat','prove_cli_ms',
                    'verify_cli_ms','proof_bytes','vk_sha256'])
        for r,o in [(4,4),(4,8),(8,4),(8,8)]:
            tool, keys = (t4,k4) if max(r,o)==4 else (t8,k8)
            for row in bench(data,work,r,o,tool,keys,int(sys.argv[7])):
                w.writerow(row)
                f.flush()
                print(*row[:-1],flush=True)
