"""One direct Groth16 proof per archived 16-client layer, sharing tree commitments."""
import base64
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from chain import LAYERS, TAU, batch, digest, require, write

PANELS = Path(__file__).resolve().parents[1]/'hierarchical_proofs/panels'
RUNS = [f'{p}-{s}' for s in range(27601, 27604) for p in ('original', 'confirmation')]
SHAPES = ('4-4', '4-5', '5-5')


def tree(name):
    path = PANELS/name
    b = json.loads((path/'bundle.json').read_text())
    pin = (path/'pin').read_text().strip()
    a = b['anchor']
    require(digest(a) == pin and f"{a['panel']}-{a['seed']}" == name, 'tree anchor')
    return b, pin


def plans(d, key_pin, private=False, *, runs=RUNS):
    groups = {s: [] for s in SHAPES}
    for name in runs:
        b, pin = tree(name)
        anchor = b['anchor']
        state = digest(['zkfedlora/flat-paired/v1', pin, key_pin, TAU])
        require(len(anchor['rounds']) == 8, 'round count')
        for i, row in enumerate(anchor['rounds'], 1):
            require(i == row['round'] and (i == 1 or row['before'] == anchor['rounds'][i-2]['after']),
                    'round continuity')
            state = digest([state, row])
            if private:
                raw = json.loads((d/name/f"raw/{anchor['seed']}-mid5-{i}.json").read_text())
                require(raw['threshold'] == TAU and digest(raw['final']) == row['after']
                        and all(raw[k] == row[k] for k in ('before', 'after', 'round', 'sources')),
                        'training replay')
            for layer, out in LAYERS.items():
                node = f'{name}-{i}-{layer}'
                rank = 4 if i == 1 else out
                xs = row[layer]['clients']
                require(len(xs) == 16, 'client count')
                p = dict(version='zkfedlora/aggregation-error/v1', round_state=digest([state, node]),
                         clients=[dict(client_id=j, adapter_digest=h, weight=1) for j,h in enumerate(xs,1)],
                         candidate_digest=row[layer]['final'], max_squared_residual=str(TAU))
                if rank != out:
                    p.update(version='zkfedlora/aggregation-error/v2', output_rank=out)
                write(d/(node+'.plan'), p)
                groups[f'{rank}-{out}'].append(node)
                if private:
                    from numeric import product, squared
                    clients, candidate = raw['clients'][layer], raw['final'][layer]
                    err = squared(sum(map(product, clients))-16*product(candidate))
                    require(err == raw['metrics'][layer]['sse'] <= TAU, 'exact residual')
                    write(d/(node+'.private'), dict(clients=clients, candidate=candidate))
    for shape, ids in groups.items():
        (d/(shape+'.txt')).write_text('\n'.join(ids))
    return groups


def encode(path):
    return base64.b64encode(path.read_bytes()).decode()


def prove(d):
    keys = {s: encode(d/('k'+s)/'vk.bin') for s in SHAPES}
    pin = digest(keys)
    (d/'flat.pin').write_text(pin+'\n')
    groups = plans(d, pin, True)
    factors, expected = [], []
    for ids in groups.values():
        for node in ids:
            w = json.loads((d/(node+'.private')).read_text())
            p = json.loads((d/(node+'.plan')).read_text())
            factors.extend(w['clients']+[w['candidate']])
            expected.extend([c['adapter_digest'] for c in p['clients']]+[p['candidate_digest']])
    write(d/'adapters.json', factors)
    batch(d, d, 'digest')
    require(json.loads((d/'digests.json').read_text()) == expected, 'commitment mismatch')
    print('matched commitments', len(expected), flush=True)
    times = {}
    for s in SHAPES:
        print('proving', s, len(groups[s]), flush=True)
        times.update(batch(d, d, 'prove', s))
        write(d/'flat_us.json', times)
    require(set(times) == set(sum(groups.values(), [])), 'missing proof')
    write(d/'flat.json', dict(keys=keys, proofs={n: encode(d/(n+'.proof')) for n in times}))


def check(tools, b, pin, *, runs=RUNS):
    require(digest(b['keys']) == pin, 'flat key pin')
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        groups = plans(d, pin, runs=runs)
        require(set(b['proofs']) == set(sum(groups.values(), [])), 'proof set')
        times = {}
        for s in SHAPES:
            (d/('vk'+s)).write_bytes(base64.b64decode(b['keys'][s], validate=True))
            for n in groups[s]:
                (d/(n+'.proof')).write_bytes(base64.b64decode(b['proofs'][n], validate=True))
            times.update(batch(tools, d, 'verify', s))
        require(set(times) == set(b['proofs']), 'incomplete verification')
        return times


if __name__ == '__main__':
    prove(Path(sys.argv[1]).resolve())
