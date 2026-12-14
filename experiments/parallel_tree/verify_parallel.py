"""Check all four public bundles and summarize synchronized measurements."""
import base64
import csv
import json
from pathlib import Path
import statistics
import sys

from bench import RUN, MODES
from chain import require, verify
import flat


def report(records, tools):
    old, _ = flat.tree(RUN)
    seen = set()
    walls = {}
    summaries = []
    for mode in MODES:
        direct = mode == 'flat'
        b = json.loads((records/(mode+'.json')).read_text())
        pin = (records/('flat.pin' if direct else 'tree.pin')).read_text().strip()
        if direct:
            times = flat.check(tools, b, pin, runs=[RUN])
        else:
            require(b['anchor']['rounds'] == old['anchor']['rounds'] and
                    b['schedule'] == old['schedule'], 'different candidate or allocation')
            _, times = verify(tools, b, pin)
        require(len(times) == (16 if direct else 80), 'proof count')
        for value in b['proofs'].values():
            proof = base64.b64decode(value, validate=True)
            require(len(proof)==164 and proof not in seen, 'wrong size or reused proof')
            seen.add(proof)
        with (records/(mode+'.csv')).open() as f:
            rows = list(csv.DictReader(f))
        require(len(rows) == 8, 'round count')
        for i,r in enumerate(rows,1):
            require(int(r['round']) == i and r['mode'] == mode and int(r['samples']) > 0
                    and float(r['cpu_s']) > 0 and int(r['peak_kib']) > 0, 'bad sample')
            require(abs(float(r['wall_s'])-float(r['leaf_s'])-float(r['direct_or_root_s'])) < .01,
                    'stage accounting')
        walls[mode] = [float(r['wall_s']) for r in rows]
        def total(k):
            return round(sum(float(r[k]) for r in rows), 6)
        summaries.append(dict(mode=mode, proofs=len(times), wall_s=total('wall_s'),
                              mean_s=round(statistics.mean(walls[mode]), 4),
                              median_s=round(statistics.median(walls[mode]), 4),
                              cpu_s=total('cpu_s'), peak_mib=round(max(int(r['peak_kib']) for r in rows)/1024, 2),
                              startup_s=rows[0]['startup_s'], leaf_s=total('leaf_s'),
                              direct_or_root_s=total('direct_or_root_s')))
    require(len(seen) == 256, 'proof total')
    for r in summaries:
        mode = r['mode']
        r['faster_than_tree1'] = sum(a<b for a,b in zip(walls[mode],walls['tree1']))
        r['faster_than_flat'] = sum(a<b for a,b in zip(walls[mode],walls['flat']))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(summaries[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(summaries)


if __name__ == '__main__':
    report(*(Path(p).resolve() for p in sys.argv[1:]))
