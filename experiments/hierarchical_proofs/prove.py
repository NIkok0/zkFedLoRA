"""Trusted replay, witness preparation and resident proving."""
import csv
import sys
import base64
import hashlib
import json
import math
from pathlib import Path

from chain import require, write, digest, batch, plans, SHAPES, LAYERS, TAU, STEP


def prepare(d, panel=None, seed=27601, *, inputs_only=False):
    from numeric import product, compress, squared

    require(panel in (None, 'original', 'confirmation') and seed in range(27601, 27604)
            and (panel or seed == 27601), 'unknown trajectory')
    base = Path(__file__).resolve().parents[1]/'hierarchical_loop'
    archive = (base/'confirmation' if panel == 'confirmation' else base)/'layers.csv'
    with archive.open() as f:
        ref = {(int(x['round']), x['layer']): x for x in csv.DictReader(f)
               if int(x['seed']) == seed and x['mode'] == 'mid5'}
    factors, rounds, schedule = [], [], []
    for i in range(1, 9):
        row = json.loads((d/f'raw/{seed}-mid5-{i}.json').read_text())
        require(row['round'] == i and row['seed'] == seed and row['mode'] == 'mid5'
                and digest(row['final']) == row['after'] and row['threshold'] == TAU, 'trajectory')
        rounds.append({k: row[k] for k in ('round', 'before', 'after', 'sources')})
        schedule.append({})
        for layer, out in LAYERS.items():
            xs, final = row['clients'][layer], row['final'][layer]
            old = ref[i, layer]
            require(len(xs) == 16 and digest(xs) == old['input_hash']
                    and all(row[k] == old[k] for k in ('before', 'after'))
                    and '|'.join(map(str, row['sources'])) == old['sources']
                    and row['nll'] == float(old['nll']), 'archive mismatch')
            sums = [sum(map(product, xs[j:j+4])) for j in range(0, 16, 4)]
            mids = [compress(x, 4, 5) for x in sums]
            top = 4*sum(map(product, mids))
            errors = [squared(x-4*product(m)) for x, m in zip(sums, mids)]
            errors.append(squared(top-16*product(final)))
            require(compress(top, 16, out) == final and
                    squared(sum(sums)-16*product(final)) == int(old['sse']) <= TAU
                    and '|'.join(map(str, errors)) == old['node_sse'], 'residual mismatch')
            units = [math.isqrt(e-1)//STEP+1 if e else 0 for e in errors]
            schedule[-1][layer] = dict(units=units)
            factors.extend(xs+mids+[final])
            for j, candidate in enumerate(mids+[final]):
                write(d/f'{i}-{layer}-{j}.private',
                      dict(clients=mids if j == 4 else xs[j*4:j*4+4], candidate=candidate))
    write(d/'adapters.json', factors)
    batch(d, d, 'digest')
    hashes = json.loads((d/'digests.json').read_text())
    require(len(hashes) == 336, 'digest count')
    for row, m in zip(rounds, schedule):
        for layer in LAYERS:
            row[layer] = dict(clients=hashes[:16], final=hashes[20])
            m[layer]['middle'] = hashes[16:20]
            hashes = hashes[21:]
    keys = {s: (d/('k'+s)/'vk.bin').read_bytes() for s in SHAPES}
    anchor = dict(rounds=rounds, vk={s: hashlib.sha256(v).hexdigest() for s,v in keys.items()})
    if panel:
        anchor.update(panel=panel, seed=seed)
    groups, tip = plans(anchor, schedule, d)
    (d/'pin').write_text(digest(anchor)+'\n')
    print('archive matched, tip', tip, flush=True)
    if inputs_only:
        return dict(anchor=anchor, schedule=schedule,
                    keys={s:base64.b64encode(v).decode() for s,v in keys.items()})
    times = {}
    for shape in SHAPES:
        times.update(batch(d, d, 'prove', shape))
        print(shape, len(times), flush=True)
    require(set(times) == set(sum(groups.values(), [])), 'incomplete proofs')
    write(d/'prove_us.json', times)
    encode = lambda b: base64.b64encode(b).decode()
    write(d/'bundle.json', dict(anchor=anchor, schedule=schedule,
          keys={s: encode(v) for s,v in keys.items()},
          proofs={n: encode((d/(n+'.proof')).read_bytes()) for n in times}))


if __name__ == '__main__':
    if len(sys.argv) == 2:
        prepare(Path(sys.argv[1]).resolve())
    elif len(sys.argv) == 4:
        prepare(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]))
    else:
        raise SystemExit('usage: prove.py DIRECTORY [PANEL SEED]')
