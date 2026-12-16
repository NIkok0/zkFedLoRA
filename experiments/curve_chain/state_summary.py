"""Check the logged two-round experiment and compute descriptive metrics."""
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

from scale import seconds
from tree import log, require


def audit(root):
    replay = (root/'replay.log').read_text().splitlines()
    require([s for s in replay if s.startswith('checked start')] ==
            ['checked start 2 4 groups', 'checked start 3 4 groups'], 'state capture')
    inner = log(root/'inner.log', 'StateInner210')
    outer = log(root/'outer.log', 'Transition210')
    log(root/'verify.log', 'Verify294')
    rows = sorted((int(r[1]),seconds(r[2]),int(r[4])) for r in inner if r[0]=='verified')
    require([i for i,_,_ in rows]==list(range(19)), 'node set')
    require([r[-1] for r in inner if r[0]=='rejected']==['0','4'], 'opening controls')
    radii = [r for _,_,r in rows]
    cap = (16<<32)//500
    totals = [sum(radii[i:i+5]) for i in (0,5)]
    inflated = sum(radii[:4])+radii[18]
    require(sum(totals)<=cap and inflated<=cap<inflated+totals[1], 'budget controls')
    require(radii[13:18]==radii[5:10], 'rollback budget')
    cases = ['rollback','mixed-start','replay','reverse','window-budget',
             'disconnect','wrong-weight','round-budget','duplicate','cross-group']
    actual = [(r[1],r[-1]) for r in outer if r[0]=='case']
    require(actual==[(case,str(local and i<5).lower()) for local in (True,False)
                     for i,case in enumerate(cases)], 'unexpected control outcome')
    counts = [(r[1],int(r[3])) for r in outer if r[0]=='local' and r[4:]==['public','1']]
    require([k for k,_ in counts]==['true','false'], 'arity')
    proofs = [seconds(r[1]) for r in outer if r[0]=='prove']
    require(len(proofs)==3, 'outer samples')
    setup, = [seconds(r[1]) for r in outer if r[0]=='setup']
    public = root/'public'
    pins = ''.join(f'{hashlib.sha256((public/f).read_bytes()).hexdigest()}  {f}\n'
                   for f in ('root.bin','digest.vk')).encode()
    require(pins==(public/'pins').read_bytes(), 'fingerprint')
    return dict(rounds=[2,3], verified_nodes=len(rows), honest_nodes=10,
                local_only_constraints=counts[0][1], full_constraints=counts[1][1],
                added_constraints=counts[1][1]-counts[0][1], rejected=cases,
                radius_sums=totals, window_cap=cap, inflated_window=inflated+totals[1],
                inner_setup_s=sum(seconds(r[-1]) for r in inner if r[0]=='setup'),
                inner_honest_s=sum(t for _,t,_ in rows[:10]),
                outer_setup_s=setup, prove_s=proofs, outer_median_s=median(proofs),
                outer_peak_KiB=max(int(r[-1]) for r in outer if 'peakKiB' in r),
                proof_B=(public/'digest.proof').stat().st_size,
                root_B=(public/'root.bin').stat().st_size, vk_B=(public/'digest.vk').stat().st_size,
                pin_sha256=hashlib.sha256(pins).hexdigest())


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
