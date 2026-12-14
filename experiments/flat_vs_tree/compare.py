"""Reverify both proof sets and pair timings by trajectory, round and projection."""
import base64
import csv
import json
import sys
from pathlib import Path

from chain import LAYERS, require, verify
from flat import PANELS, RUNS, check, tree


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def compare(tools, public, measurements=None):
    b = json.loads((public/'flat.json').read_text())
    pin = (public/'flat.pin').read_text().strip()
    checks = check(tools, b, pin)
    print('Flat verified', len(checks))
    if measurements:
        proving = json.loads((measurements/'flat_us.json').read_text())
        require(set(proving) == set(checks), 'flat timings')
        save(public/'flat.csv', [dict(node=n, prove_us=proving[n], verify_us=t) for n,t in checks.items()])
    recorded = read(public/'flat.csv')
    flat = {r['node']:r for r in recorded}
    require(len(recorded) == len(flat) == 96 and set(flat) == set(checks), 'flat coverage')
    pairs = []
    for name in RUNS:
        bundle, anchor_pin = tree(name)
        _, verified = verify(tools, bundle, anchor_pin)
        rows = read(PANELS/name/'nodes.csv')
        nodes = {r['node']:r for r in rows}
        require(len(rows) == len(nodes) == 80 and set(nodes) == set(verified), 'tree coverage')
        for i in range(1,9):
            for layer in LAYERS:
                prefix = f'{i}-{layer}'
                n = f'{name}-{prefix}'
                ids = [f'{prefix}-{j}' for j in range(5)]
                pair = dict(run=name, round=i, layer=layer)
                for metric in ('prove_us', 'verify_us'):
                    pair['flat_'+metric] = int(flat[n][metric])
                    pair['tree_'+metric] = sum(int(nodes[j][metric]) for j in ids)
                pair['flat_bytes'] = len(base64.b64decode(b['proofs'][n]))
                pair['tree_bytes'] = sum(len(base64.b64decode(bundle['proofs'][j])) for j in ids)
                require((pair['flat_bytes'], pair['tree_bytes']) == (164,820), 'proof size')
                pairs.append(pair)
    if measurements:
        save(public/'pairs.csv', pairs)
    require(read(public/'pairs.csv') == [{k:str(v) for k,v in r.items()} for r in pairs], 'paired CSV')
    print('Tree verified', 5*len(pairs))
    for name in RUNS+['total']:
        group = [r for r in pairs if name == 'total' or r['run'] == name]
        print(name, {k:sum(r[k] for r in group) for k in pairs[0] if '_' in k})
    print('Flat faster on', sum(r['flat_prove_us'] < r['tree_prove_us'] for r in pairs), 'layers')
    target = RUNS[0]+'-1-out_proj'
    for other in [RUNS[0]+'-2-out_proj', RUNS[1]+'-1-out_proj', RUNS[2]+'-1-out_proj']:
        altered = dict(b, proofs={**b['proofs'], target:b['proofs'][other]})
        try:
            check(tools, altered, pin)
        except RuntimeError as err:
            require('rejected '+target in str(err), str(err))
        else:
            raise AssertionError('replay accepted')
    print('Rejected same-shape round, panel and seed substitutions')


if __name__ == '__main__':
    compare(*(Path(p).resolve() for p in sys.argv[1:]))
