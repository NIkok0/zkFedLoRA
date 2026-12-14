"""Public statement reconstruction for the pilot and paired TinyStories panels."""
import base64
import hashlib
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

LAYERS = {'out_proj': 4, 'v_proj': 5}
SHAPES = ('4-5', '5-5', '5-4')
TAU = (16*65536**2)**2//500**2
STEP = math.isqrt(TAU)//64


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def write(path, x):
    path.write_text(json.dumps(x, separators=(',', ':')))


def batch(tools, folder, action, shape='5-5'):
    env = dict(os.environ, HIERARCHY_ACTION=action, HIERARCHY_SHAPE=shape)
    result = subprocess.run([tools/('helper'+shape[0]), '-test.run=^TestHierarchyBatch$',
                             '-test.timeout=60m', '-test.v'], env=env, cwd=folder,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode or '--- PASS: TestHierarchyBatch' not in result.stdout:
        raise RuntimeError(result.stdout[-1500:])
    return {s.split()[3]: int(s.split()[4]) for s in result.stdout.splitlines()
            if s.startswith('NODE ')}


def plans(anchor, schedule, folder):
    require(len(schedule) == len(anchor['rounds']) == 8, 'round count')
    domain = 'zkfedlora/hierarchy/panels/v1' if 'panel' in anchor else 'zkfedlora/hierarchy/27601/v1'
    state = digest([domain, TAU, STEP, digest(anchor)])
    groups = {s: [] for s in SHAPES}
    for i, (row, manifest) in enumerate(zip(anchor['rounds'], schedule), 1):
        require(row['round'] == i and (i == 1 or row['before'] == anchor['rounds'][i-2]['after']),
                'discontinuous state')
        require(set(manifest) == set(LAYERS), 'layer set')
        state = digest([state, i, row, manifest])
        for layer, out in LAYERS.items():
            public = row[layer]
            m = manifest[layer]
            mids, units = m['middle'], m['units']
            require(set(m) == {'middle', 'units'} and len(mids) == 4 and
                    len(public['clients']) == 16, 'group count')
            require(len(units) == 5 and all(type(u) is int and u >= 0 for u in units)
                    and sum(units) <= 64, 'radius budget')
            for j in range(5):
                node = f'{i}-{layer}-{j}'
                r, k = (5, out) if j == 4 else (4 if i == 1 else out, 5)
                start = 0 if j == 4 else j*4
                xs = mids if j == 4 else public['clients'][start:start+4]
                p = dict(version='zkfedlora/aggregation-error/v1', round_state=digest([state, node]),
                         clients=[dict(client_id=start+n, adapter_digest=h, weight=4 if j == 4 else 1)
                                  for n, h in enumerate(xs, 1)],
                         candidate_digest=public['final'] if j == 4 else mids[j],
                         max_squared_residual=str((STEP*units[j])**2))
                if r != k:
                    p.update(version='zkfedlora/aggregation-error/v2', output_rank=k)
                write(folder/(node+'.plan'), p)
                groups[f'{r}-{k}'].append(node)
    for shape, ids in groups.items():
        (folder/(shape+'.txt')).write_text('\n'.join(ids))
    return groups, state


def verify(tools, bundle, pin):
    anchor = bundle['anchor']
    require(digest(anchor) == pin, 'anchor pin')
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        groups, state = plans(anchor, bundle['schedule'], folder)
        ids = set(sum(groups.values(), []))
        require(set(bundle['proofs']) == ids, 'proof set')
        for node in ids:
            (folder/(node+'.proof')).write_bytes(base64.b64decode(bundle['proofs'][node], validate=True))
        times = {}
        for shape in SHAPES:
            vk = base64.b64decode(bundle['keys'][shape], validate=True)
            require(hashlib.sha256(vk).hexdigest() == anchor['vk'][shape], 'key pin')
            (folder/('vk'+shape)).write_bytes(vk)
            times.update(batch(tools, folder, 'verify', shape))
        require(set(times) == ids, 'incomplete batch')
        return state, times


if __name__ == '__main__':
    import sys
    tip, checks = verify(Path(sys.argv[1]).resolve(), json.loads(Path(sys.argv[2]).read_text()), sys.argv[3])
    print('verified', len(checks), tip)
