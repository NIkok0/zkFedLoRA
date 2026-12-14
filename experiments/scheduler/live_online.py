"""P2.8.4 live tree benchmark. Every pass writes its own fresh Groth16 proofs."""
import csv
import os
from pathlib import Path
import sys
import threading
import time

import bench
import flat
from chain import require, write
from online import Online
from prove import prepare
from schedule import fit, traces

RUN = 'confirmation-27602'
BUDGET = 4096


def stop_pool(pool):
    for workers in pool.values():
        for p in workers:
            p.stdin.close()
            if p.wait(timeout=30):
                raise RuntimeError('worker failure')
    pool.clear()


def load_pool(folder, pool, count):
    cores = sorted(os.sched_getaffinity(0))
    for label,shape,size in [('4-5','4-5',count), ('5-5','5-5',count),
                             ('root-out_proj','5-4',1), ('root-v_proj','5-5',1)]:
        pool[label] = []
        for j in range(size):
            pool[label].append(bench.start(folder,shape,cores[j::size]))
        for p in pool[label]:
            bench.expect(p, f'READY {8//size} {8//size}')


def measure(folder, out, public, policy):
    agent = Online(fit(traces()), BUDGET, 8, groups=True)
    pool, active = {}, None
    (folder/'out').mkdir()
    try:
        with (out/(policy+'.csv')).open('w') as f:
            for i in range(1,9):
                mode = agent.select() if policy=='online' else policy
                count = int(mode[-1])
                reload_s = 0
                if active != mode:
                    t = time.perf_counter()
                    stop_pool(pool)
                    load_pool(folder,pool,count)
                    reload_s = time.perf_counter()-t
                    active = mode
                pids = [p.pid for ps in pool.values() for p in ps]+[os.getpid()]
                peaks, stop = [0,0], threading.Event()
                sampler = threading.Thread(target=bench.sample,args=(pids,stop,peaks))
                sampler.start()
                try:
                    start = time.perf_counter()
                    for name in bench.LAYERS:
                        bench.layer(pool,i,name,count,RUN)
                    elapsed = time.perf_counter()-start
                finally:
                    stop.set()
                    sampler.join()
                require(peaks[1]>0 and not sampler.is_alive(), 'memory sampling failed')
                if policy=='online':
                    agent.observe(elapsed,peaks[0],reload_s)
                row = dict(round=i,mode=mode,load_s=reload_s,wall_s=elapsed,peak_kib=peaks[0])
                if i==1:
                    writer = csv.DictWriter(f,fieldnames=list(row),lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(policy,row,flush=True)
    finally:
        stop_pool(pool)
    proofs = {p.stem:flat.encode(p) for p in sorted((folder/'out').glob('*.proof'))}
    require(len(proofs)==80, 'proof count')
    write(out/(policy+'.json'),dict(public, proofs=proofs))
    (folder/'out').rename(folder/('out-'+policy))


def run(d):
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
    require(len(os.sched_getaffinity(0))==8,'CPU budget')
    folder = d/'control'
    public = prepare(folder,'confirmation',27602,inputs_only=True)
    old,_ = flat.tree(RUN)
    require(public['anchor']['rounds']==old['anchor']['rounds'] and
            public['schedule']==old['schedule'], 'different trajectory')
    out = d/'records'
    out.mkdir()
    (out/'tree.pin').write_bytes((folder/'pin').read_bytes())
    for policy in ('tree2','online','tree1'):
        measure(folder,out,public,policy)


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve())
