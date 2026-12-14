"""Independent public checks plus causal replay of recorded online decisions."""
import csv
import json
import sys
from pathlib import Path

import flat
from chain import require, verify
from live_online import RUN, BUDGET
from online import Online
from online_replay import output, compare
from schedule import fit, traces


def audit(records,tools):
    old,_ = flat.tree(RUN)
    pin = (records/'tree.pin').read_text().strip()
    profile = fit(traces())
    seen = set()
    costs, loads, rss = {}, {}, {}
    for policy in ('tree2','online','tree1'):
        agent = Online(profile,BUDGET,8,groups=True)
        bundle = json.loads((records/(policy+'.json')).read_text())
        require(bundle['anchor']['rounds']==old['anchor']['rounds'] and
                bundle['schedule']==old['schedule'], 'different inputs')
        _, times = verify(tools,bundle,pin)
        values = set(bundle['proofs'].values())
        require(len(times)==len(values)==80 and not seen.intersection(values),'duplicate proofs')
        seen.update(values)
        with (records/(policy+'.csv')).open() as f:
            rows = list(csv.DictReader(f))
        require(len(rows)==8,'missing rounds')
        previous = None
        for i,r in enumerate(rows,1):
            m = agent.select() if policy=='online' else policy
            require(int(r['round'])==i and r['mode']==m and float(r['wall_s'])>0 and
                    int(r['peak_kib'])>0 and float(r['load_s'])>=0 and
                    (float(r['load_s'])>0)==(previous!=m),'decision mismatch')
            if policy=='online':
                agent.observe(float(r['wall_s']),int(r['peak_kib']),float(r['load_s']))
            previous = m
        wall = [float(r['wall_s']) for r in rows]
        peaks = [int(r['peak_kib']) for r in rows]
        load = sum(float(r['load_s']) for r in rows)
        if policy!='online':
            costs[policy],loads[policy],rss[policy] = wall,load,peaks
        print(policy,len(times),[r['mode'] for r in rows], 'load',load,'prove',sum(wall),
              'total',sum(wall)+load,'peak_mib',max(peaks)/1024,file=sys.stderr)
    output(compare(profile,costs,loads,rss,BUDGET,groups=True))


if __name__=='__main__':
    audit(*(Path(p).resolve() for p in sys.argv[1:]))
