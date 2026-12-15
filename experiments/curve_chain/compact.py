"""Audit matched P2.9.6 logs. Timings are descriptive, in seconds."""
import json
import sys
from pathlib import Path
from statistics import median

from tree import log, require
from scale import seconds


def audit(folder, mode):
    ref = mode == 'reference'
    inner = log(folder/'inner.log', 'Inner295' if ref else 'Inner296')
    outer = log(folder/'outer.log', 'Tree295')
    log(folder/'verify.log', 'Verify294')
    nodes = sorted((int(r[1]),r[2],seconds(r[3])) for r in inner if r[0]=='verified')
    require([i for i,_,_ in nodes]==list(range(13)), 'missing nodes')
    require([v for _,v,_ in nodes]==['valid']*10+['disconnect','weight','budget'], 'variants')
    layouts = {'reference':[9], 'packed':[7], 'split':[3,6]}
    arities = [int(r[-1]) for r in inner if r[0]=='inner' and 'public' in r]
    require(arities==layouts[mode], 'public layout')
    if not ref:
        require([int(r[-1]) for r in inner if r[:2]==['rejected','metadata']]==[0,4], 'metadata controls')
    setups = [seconds(r[-1]) for r in inner if r[0]=='setup']
    require(len(setups)==len(arities), 'setup count')
    cases = ['disconnect','wrong-weight','over-budget','duplicate','cross-round']
    controls = [(r[0],r[-1]) for r in outer if r[1:3]==['recomputed-root','accepted']]
    require(controls==[(name,v) for v in ('true','false') for name in cases], 'controls')
    counts = [(r[1],int(r[3])) for r in outer if r[0]=='ablate' and r[4:]==['public','1']]
    require([a for a,_ in counts]==['true','false'], 'outer shape')
    setup, = [seconds(r[1]) for r in outer if r[0]=='setup']
    proves = [seconds(r[1]) for r in outer if r[0]=='prove']
    require(len(proves)==3, 'proving samples')
    public = folder/'public'
    return dict(group_fields=arities[0], root_fields=arities[-1],
                inner_fields=8*arities[0]+2*arities[-1],
                inner_constraints=[int(r[r.index('constraints')+1]) for r in inner if r[0]=='inner'],
                inner_setup_s=sum(setups), inner_honest_s=sum(t for _,_,t in nodes[:10]),
                outer_constraints=counts[-1][1], outer_ablation=counts[0][1],
                outer_setup_s=setup, outer_median_s=median(proves),
                outer_peak_KiB=max(int(r[-1]) for r in outer if 'peakKiB' in r),
                proof_B=(public/'digest.proof').stat().st_size,
                root_B=(public/'root.bin').stat().st_size,
                vk_B=(public/'digest.vk').stat().st_size, rejected=cases)


if __name__=='__main__':
    root = Path(sys.argv[1])
    modes = ['reference','packed','split']
    anchors = {(root/m/'public/root.bin').read_bytes() for m in modes}
    require(len(anchors)==1 and len(next(iter(anchors)))==48, 'anchor mismatch')
    print(json.dumps({m:audit(root/m,m) for m in modes},indent=2))
