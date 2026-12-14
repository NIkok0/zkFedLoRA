"""Reconstruct all public statements and exercise negative controls."""
import base64
import copy
import csv
import json
import sys
import tempfile
from pathlib import Path

from chain import batch, plans, require, verify


def audit(tools, public, measurements=None):
    bundle = json.loads((public/'bundle.json').read_text())
    pin = (public/'pin').read_text().strip()
    tip, times = verify(tools, bundle, pin)
    print('accepted', len(times), tip)
    proofs = bundle['proofs']
    if measurements:
        proving = json.loads((measurements/'prove_us.json').read_text())
        with tempfile.TemporaryDirectory() as tmp, (public/'nodes.csv').open('w') as f:
            groups, _ = plans(bundle['anchor'], bundle['schedule'], Path(tmp))
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['shape', 'node', 'prove_us', 'verify_us', 'bytes'])
            for shape, ids in groups.items():
                for n in ids:
                    w.writerow([shape, n, proving[n], times[n], len(base64.b64decode(proofs[n]))])

    def reject(label, expected, mutate):
        b = copy.deepcopy(bundle)
        mutate(b)
        try:
            verify(tools, b, pin)
        except (ValueError, RuntimeError) as e:
            require(expected in str(e), str(e))
            print('rejected', label)
            return
        raise AssertionError(label)

    node = '1-out_proj-0'
    def replace(n, value):
        return lambda b: b['proofs'].update({n: value})
    bad = bytearray(base64.b64decode(proofs[node]))
    bad[12] ^= 1
    reject('bit flip', 'rejected '+node, replace(node, base64.b64encode(bad).decode()))
    reject('swap group', 'rejected '+node, replace(node, proofs['1-out_proj-1']))
    reject('prior round root', 'rejected 2-out_proj-4', replace('2-out_proj-4', proofs['1-out_proj-4']))
    reject('missing root', 'proof set', lambda b: b['proofs'].pop('8-v_proj-4'))
    reject('anchor', 'anchor pin', lambda b: b['anchor']['rounds'][1].update(before='00'*32))
    reject('key', 'key pin', lambda b: b['keys'].update({'4-5': bundle['keys']['5-5']}))
    reject('over budget', 'radius budget', lambda b: b['schedule'][0]['out_proj'].update(units=[13]*5))
    reject('middle substitution', 'rejected '+node,
           lambda b: b['schedule'][0]['out_proj']['middle'].reverse())
    changed = copy.deepcopy(bundle['schedule'])
    changed[0]['out_proj']['units'][0] -= 1
    reject('within budget', 'rejected '+node, lambda b: b.update(schedule=changed))

    # Isolate propagation. Verify an untouched round-two proof against a changed
    # round-one budget history without testing any round-one proof first.
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        plans(bundle['anchor'], changed, d)
        n = '2-out_proj-0'
        (d/'4-5.txt').write_text(n)
        (d/'vk4-5').write_bytes(base64.b64decode(bundle['keys']['4-5']))
        (d/(n+'.proof')).write_bytes(base64.b64decode(proofs[n]))
        try:
            batch(tools, d, 'verify', '4-5')
        except RuntimeError as e:
            require('rejected '+n in str(e), str(e))
            print('rejected changed prefix at round two')
        else:
            raise AssertionError('unbound prefix')


if __name__ == '__main__':
    audit(*(Path(p).resolve() for p in sys.argv[1:]))
