"""Verify six public bundles, run cross-trajectory controls and regenerate metrics."""
import base64
import csv
import json
import math
import statistics
import sys
from pathlib import Path

from audit import audit
from chain import TAU, STEP, LAYERS, require, verify

HERE = Path(__file__).resolve().parent
LOOP = HERE.parent/'hierarchical_loop'


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(root, tools):
    windows = [{r['window_sha256'] for r in read(path/'data_windows.csv')}
               for path in (HERE.parent/'results/tinystories_alignment_long_horizon', LOOP/'confirmation')]
    require(len(windows[0] | windows[1]) == 1792, 'window overlap')
    runs, summary = {}, []
    for panel, archive in [('original', LOOP), ('confirmation', LOOP/'confirmation')]:
        for seed in range(27601, 27604):
            name = f'{panel}-{seed}'
            d = root/name
            bundle = json.loads((d/'bundle.json').read_text())
            pin = (d/'pin').read_text().strip()
            anchor = bundle['anchor']
            require((anchor['panel'], anchor['seed']) == (panel, seed), 'wrong run')
            audit(tools, d)
            runs[panel, seed] = bundle, pin
            ref = {(int(r['round']), r['layer']):r for r in read(archive/'layers.csv')
                   if int(r['seed']) == seed and r['mode'] == 'mid5'}
            uniforms, allocations = [], []
            for i, m in enumerate(bundle['schedule'], 1):
                both = True
                for layer in LAYERS:
                    r = ref[i, layer]
                    state = anchor['rounds'][i-1]
                    require(all(state[k] == r[k] for k in ('before', 'after')), 'state mismatch')
                    errors = list(map(int, r['node_sse'].split('|')))
                    units = [math.isqrt(e-1)//STEP+1 if e else 0 for e in errors]
                    require(m[layer]['units'] == units and int(r['sse']) <= TAU, 'budget mismatch')
                    both &= max(errors) <= (math.isqrt(TAU)//5)**2
                    allocations.append(sum(units))
                uniforms.append(both)
            nodes = read(d/'nodes.csv')
            require(len(nodes) == 80 and {n['node'] for n in nodes} == set(bundle['proofs']), 'coverage')
            for n in nodes:
                require(len(base64.b64decode(bundle['proofs'][n['node']])) == int(n['bytes']) == 164,
                        'proof length')
            totals = {k:sum(int(n[k]) for n in nodes) for k in ('prove_us','verify_us','bytes')}
            summary.append(dict(panel=panel, seed=seed, proofs=len(nodes), **totals,
                                uniform_prefix=(uniforms+[False]).index(False),
                                max_units=max(allocations), initial=ref[1,'out_proj']['initial'],
                                final=ref[8,'out_proj']['nll']))
    require(len({p for b,p in runs.values()}) == 6, 'duplicate pin')
    require(all(b['keys'] == bundle['keys'] for b,p in runs.values()), 'different keys')
    for (panel, seed), (b, pin) in runs.items():
        other = 'original' if panel == 'confirmation' else 'confirmation'
        for src in [(other, seed), (panel, 27601+(seed-27600)%3)]:
            node = '1-out_proj-0'
            replaced = dict(b, proofs={**b['proofs'], node:runs[src][0]['proofs'][node]})
            try:
                verify(tools, replaced, pin)
            except RuntimeError as e:
                require('rejected '+node in str(e), str(e))
            else:
                raise AssertionError('foreign proof accepted')
    print('Rejected 12 cross-run substitutions')
    w = csv.DictWriter(sys.stdout, fieldnames=list(summary[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(summary)
    for k in ('prove_us','verify_us'):
        values = [s[k] for s in summary]
        print(k, 'total', sum(values), 'mean', statistics.mean(values), 'sample sd', statistics.stdev(values))


if __name__ == '__main__':
    summarize(Path(sys.argv[1]), Path(sys.argv[2]).resolve())
