"""Reconstruct selected rounds from the matched original-panel trajectory."""
import math
import json
import sys
from pathlib import Path

from numeric import compress, product, squared
from chain import plans, write, digest, require, TAU, STEP


def prepare(d, last=2, seed=27601):
    src = Path(__file__).resolve().parents[1]/f'hierarchical_proofs/panels/original-{seed}'
    b = json.loads((src/'bundle.json').read_text())
    require(digest(b['anchor']) == (src/'pin').read_text().strip(), 'anchor')
    groups,_ = plans(b['anchor'], b['schedule'], d)
    for number in range(2, last + 1):
        prepare_round(d, b, groups, number, seed)


def prepare_round(d, b, groups, number, seed=27601):
    r = json.loads((d/f'raw/{seed}-mid5-{number}.json').read_text())
    require(r['threshold']==TAU and digest(r['final'])==b['anchor']['rounds'][number-1]['after'], 'candidate')
    xs, y = r['clients']['v_proj'], r['final']['v_proj']
    sums = [sum(map(product,xs[j:j+4])) for j in range(0,16,4)]
    mid = [compress(s,4,5) for s in sums]
    errors = [squared(s-4*product(m)) for s,m in zip(sums,mid)]
    errors.append(squared(4*sum(map(product,mid))-16*product(y)))
    require(squared(sum(sums)-16*product(y)) <= TAU, 'exact residual')
    require([(math.isqrt(e-1)//STEP+1) if e else 0 for e in errors]
            == b['schedule'][number-1]['v_proj']['units'], 'budget')
    for i,c in enumerate(mid+[y]):
        node = f'{number}-v_proj-{i}'
        require(node in groups['5-5'], 'shape')
        write(d/(node+'.private'),dict(clients=mid if i==4 else xs[4*i:4*i+4],candidate=c))


if __name__ == '__main__':
    prepare(Path(sys.argv[1]), 8 if sys.argv[2:] == ["--scale"] else 2)
