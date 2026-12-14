"""Replay the scheduler and check its live experiment with public data only."""
import base64
import csv
import json
import sys
from pathlib import Path
import flat
from chain import require, verify
from schedule import fit, traces, choose


def audit(path, tools):
    dec = json.loads((path/'decision.json').read_text())
    run = dec['run']
    old, _ = flat.tree(run)
    expected = choose(fit(traces()),dec['memory_mib'],8,groups=dec['groups'])
    require(dec['rounds']==8 and all(dec[k]==v for k,v in expected.items()), 'decision mismatch')
    modes = [r['mode'] for r in expected['feasible']]
    require(modes and dec['modes'] in (modes, modes[:1]), 'execution order')
    seen = set()
    for mode in dec['modes']:
        bundle = json.loads((path/(mode+'.json')).read_text())
        if mode == 'flat':
            times = flat.check(tools,bundle,(path/'flat.pin').read_text().strip(),runs=[run])
        else:
            require(bundle['anchor']['rounds']==old['anchor']['rounds']
                    and bundle['schedule']==old['schedule'], 'trajectory mismatch')
            _, times = verify(tools,bundle,(path/'tree.pin').read_text().strip())
        for proof in bundle['proofs'].values():
            raw = base64.b64decode(proof,validate=True)
            require(len(raw)==164 and raw not in seen,'duplicate or wrong size')
            seen.add(raw)
        with (path/(mode+'.csv')).open() as f:
            rows = list(csv.DictReader(f))
        require(len(rows)==8 and all(r['mode']==mode and int(r['round'])==i and
                float(r['wall_s'])>0 and int(r['samples'])>0 and int(r['peak_kib'])>0
                for i,r in enumerate(rows,1)), 'invalid measurements')
        startup = float(rows[0]['startup_s'])
        wall = sum(float(r['wall_s']) for r in rows)
        peak = max(int(r['peak_kib']) for r in rows)
        yield dict(mode=mode, selected=int(mode==expected['selected']), verified=len(times),
                   predicted_s=next(r['seconds'] for r in expected['feasible'] if r['mode']==mode),
                   startup_s=startup, proving_s=round(wall,6), total_s=round(startup+wall,6),
                   peak_mib=round(peak/1024,2), within_budget=int(peak<=dec['memory_mib']*1024))


if __name__ == '__main__':
    results = list(audit(*(Path(p).resolve() for p in sys.argv[1:])))
    w = csv.DictWriter(sys.stdout, fieldnames=list(results[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(results)
