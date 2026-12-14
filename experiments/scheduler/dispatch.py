"""Execute a calibrated eight-round cold job on prepared private inputs."""
import argparse
import json
import os
from pathlib import Path

import bench
import flat
from chain import digest, require, write
from prove import prepare
from schedule import choose, fit, traces


def execute(d, run, mib, groups=False, controls=False):
    cpus = sorted(os.sched_getaffinity(0))[:8]
    require(len(cpus)==8, 'eight CPUs required')
    os.sched_setaffinity(0, cpus)
    decision = choose(fit(traces()), mib, 8, groups=groups)
    require(decision['selected'], 'no mode fits budget')
    modes = [r['mode'] for r in decision['feasible']]
    if not controls:
        modes = modes[:1]
    records = d/'records'
    records.mkdir()
    write(records/'decision.json', dict(run=run, memory_mib=mib, groups=groups,
                                       rounds=8, modes=modes, **decision))
    print('decision', decision, flush=True)
    if any(m!='flat' for m in modes):
        t = d/'control'
        panel, seed = run.split('-')
        b = prepare(t, panel, int(seed), inputs_only=True)
        old, _ = flat.tree(run)
        require(b['anchor']['rounds']==old['anchor']['rounds'] and b['schedule']==old['schedule'],
                'trajectory mismatch')
        write(t/'public.json', b)
        (records/'tree.pin').write_bytes((t/'pin').read_bytes())
    if 'flat' in modes:
        keys = {s:flat.encode(d/('k'+s)/'vk.bin') for s in flat.SHAPES}
        pin = digest(keys)
        flat.plans(d, pin, True, runs=[run])
        write(d/'public.json', dict(keys=keys))
        (records/'flat.pin').write_text(pin+'\n')
    for mode in modes:
        bench.measure(d if mode=='flat' else d/'control',mode,records,run=run)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('work', type=Path)
    p.add_argument('run', choices=flat.RUNS)
    p.add_argument('--memory-mib', type=int, required=True)
    p.add_argument('--groups', action='store_true')
    p.add_argument('--controls', action='store_true', help='also benchmark other admitted modes')
    a = p.parse_args()
    execute(a.work.resolve(), a.run, a.memory_mib, a.groups, a.controls)
