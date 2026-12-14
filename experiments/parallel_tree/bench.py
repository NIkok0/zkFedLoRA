"""P2.8.2. One local process per resident key and worker slot."""
import csv
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import flat
from chain import LAYERS, digest, require, write
from prove import prepare

RUN = 'original-27601'
MODES = ('flat', 'tree1', 'tree2', 'tree4')
CLOCK = os.sysconf('SC_CLK_TCK')


def inputs(d):
    t = d/'control'
    tree = prepare(t, 'original', 27601, inputs_only=True)
    old, _ = flat.tree(RUN)
    require(tree['anchor']['rounds'] == old['anchor']['rounds']
            and tree['schedule'] == old['schedule'], 'paired replay mismatch')
    write(t/'public.json', tree)
    keys = {s:flat.encode(d/('k'+s)/'vk.bin') for s in flat.SHAPES}
    pin = digest(keys)
    flat.plans(d, pin, True, runs=[RUN])
    write(d/'public.json', dict(keys=keys))
    (d/'pin').write_text(pin+'\n')


def start(folder, shape, cores):
    mask = ','.join(map(str,cores))
    cmd = ['taskset', '-c', mask, str(folder/('helper'+shape[0])),
           '-test.run=^TestParallelTreeWorker$', '-test.timeout=60m', '-test.v']
    return subprocess.Popen(cmd, cwd=folder, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1,
                            env=dict(os.environ, GOMAXPROCS=str(len(cores)), PARALLEL_TREE_SHAPE=shape))


def expect(p, target):
    tail = []
    for line in p.stdout:
        if line.strip() == target:
            return
        tail = tail[-10:]+[line]
    raise RuntimeError(f'worker failed awaiting {target}: {tail}')


def send(p, node):
    p.stdin.write(node+'\n')
    p.stdin.flush()


def cpu(pids):
    ticks = 0
    for pid in pids:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        ticks += int(fields[11])+int(fields[12])
    return ticks/CLOCK


def sample(pids, stop, peaks):
    paths = [Path(f'/proc/{pid}/status') for pid in pids]
    while True:
        rss = sum(int(path.read_text().split('VmRSS:')[1].split()[0]) for path in paths)
        peaks[0] = max(peaks[0], rss)
        peaks[1] += 1
        if stop.wait(.02):
            return


def layer(pool, i, name, count, run=RUN):
    r = 4 if i == 1 else LAYERS[name]
    prefix = f'{i}-{name}'
    begin = time.perf_counter()
    if count == 0:
        p = pool[f'{r}-{LAYERS[name]}'][0]
        node = run+'-'+prefix
        send(p, node)
        expect(p, 'DONE '+node)
        return 0., time.perf_counter()-begin
    workers = pool[f'{r}-5']
    for j in range(4):
        send(workers[j%count], f'{prefix}-{j}')
    for j in range(4):
        expect(workers[j%count], f'DONE {prefix}-{j}')
    mid = time.perf_counter()
    p = pool['root-'+name][0]
    send(p, prefix+'-4')
    expect(p, 'DONE '+prefix+'-4')
    return mid-begin, time.perf_counter()-mid


def measure(folder, mode, records, *, run=RUN):
    count = 0 if mode=='flat' else int(mode[-1])
    all_cpu = sorted(os.sched_getaffinity(0))
    require(len(all_cpu) == 8, 'need eight CPUs')
    pool = {}
    (folder/'out').mkdir()
    try:
        start_time = time.perf_counter()
        specs = [(s,s,1) for s in flat.SHAPES] if not count else [
            ('4-5','4-5',count), ('5-5','5-5',count),
            ('root-out_proj','5-4',1), ('root-v_proj','5-5',1)]
        for label,shape,size in specs:
            pool[label] = []
            for j in range(size):
                p = start(folder, shape, all_cpu[j::size])
                pool[label].append(p)
            for p in pool[label]:
                expect(p, f'READY {8//size} {8//size}')
        pids = [p.pid for ps in pool.values() for p in ps]+[os.getpid()]
        startup = time.perf_counter()-start_time
        print(mode,'ready',round(startup,2),flush=True)
        with (records/(mode+'.csv')).open('w') as f:
            for i in range(1,9):
                stop = threading.Event()
                peaks = [0,0]
                monitor = threading.Thread(target=sample, args=(pids,stop,peaks))
                monitor.start()
                try:
                    before = cpu(pids)
                    begin = time.perf_counter()
                    timings = [layer(pool,i,name,count,run) for name in LAYERS]
                    elapsed = time.perf_counter()-begin
                    cost = cpu(pids)-before
                finally:
                    stop.set()
                    monitor.join()
                require(peaks[1] > 0 and cost > 0, 'sampling failed')
                row = dict(mode=mode, round=i, wall_s=round(elapsed,6), cpu_s=round(cost,3),
                           leaf_s=round(sum(t[0] for t in timings),6),
                           direct_or_root_s=round(sum(t[1] for t in timings),6),
                           peak_kib=peaks[0], samples=peaks[1], resident_processes=len(pids)-1,
                           startup_s=round(startup,6) if i==1 else '')
                if i == 1:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(mode,i,row['wall_s'],row['cpu_s'],peaks[0],flush=True)
    finally:
        for ps in pool.values():
            for p in ps:
                p.stdin.close()
                if p.wait(timeout=30):
                    print('worker exit',p.returncode,flush=True)
    bundle = json.loads((folder/'public.json').read_text())
    files = list((folder/'out').glob('*.proof'))
    require(len(files) == (80 if count else 16), 'incomplete proof set')
    bundle['proofs'] = {p.stem:flat.encode(p) for p in sorted(files)}
    write(records/(mode+'.json'), bundle)
    (folder/'out').rename(folder/('out-'+mode))


if __name__ == '__main__':
    d = Path(sys.argv[1]).resolve()
    allowed = sorted(os.sched_getaffinity(0))[:8]
    os.sched_setaffinity(0, allowed)
    if sys.argv[2] == 'prepare':
        inputs(d)
        (d/'records').mkdir()
        for mode,folder in [('flat',d), ('tree',d/'control')]:
            (d/'records'/(mode+'.pin')).write_bytes((folder/'pin').read_bytes())
    else:
        for mode in sys.argv[2:]:
            require(mode in MODES, 'mode')
            measure(d if mode=='flat' else d/'control', mode, d/'records')
