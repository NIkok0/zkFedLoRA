"""Audit the two complete tree runs from the exported logs and public files."""
import json
import sys
from pathlib import Path
from statistics import median

from scale import seconds


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def log(path, test):
    text = path.read_text()
    require(f'--- PASS: Test{test} ' in text, path)
    return [line.split() for line in text.splitlines() if line.strip()]


def results(folder, linked):
    inner = log(folder/'inner.log', 'Inner295' if linked else 'Inner292')
    outer = log(folder/'outer.log', 'Tree295' if linked else 'Digest294')
    log(folder/'verify.log', 'Verify294')
    inner_count, = [int(r[2]) for r in inner if r[:2] == ['inner','constraints']]
    public = folder/'public'
    if linked:
        nodes = [r for r in inner if r[0] == 'verified']
        require([int(r[1]) for r in nodes] == list(range(13)), 'missing node')
        require([r[2] for r in nodes] == ['valid']*10 + ['disconnect','weight','budget'], 'variants')
        times = [seconds(r[3]) for r in nodes[:10]]
        radii = [int(r[5]) for r in nodes]
        cap = (16 << 32)//500
        require(sum(radii[:4])+radii[12] > cap, 'invalid budget control')
        totals = [sum(radii[i:i+5]) for i in (0,5)]
        require(max(totals) <= cap, 'budget')
        counts = [int(r[3]) for r in outer if r[0]=='ablate' and r[4:] == ['public','1']]
        require(len(counts)==2 and counts[0]<counts[1], 'ablation')
        cases = ['disconnect','wrong-weight','over-budget','duplicate','cross-round']
        observed = [(r[0],r[3]) for r in outer if r[1:3] == ['recomputed-root','accepted']]
        require(observed == [(name,b) for b in ('true','false') for name in cases], 'controls')
        extra = dict(ablation_constraints=counts[0], added_constraints=counts[1]-counts[0],
                     rejected=cases, radius_sums=totals, radius_cap=cap)
        count = counts[1]
    else:
        times = [seconds(r[3]) for r in inner if r[:2]==['inner','prove']]
        count, = [int(r[2]) for r in outer if r[:2]==['outer','constraints']]
        extra = {}
    proofs = [seconds(r[1]) for r in outer if r[0]=='prove']
    setup, = [seconds(r[1]) for r in outer if r[0]=='setup']
    require(len(proofs)==3 and len(times)==10, 'sample count')
    return dict(inner_constraints=inner_count, inner_total_s=sum(times),
                outer_constraints=count, setup_s=setup, outer_median_s=median(proofs),
                peak_KiB=max(int(r[-1]) for r in outer if 'peakKiB' in r),
                proof_B=(public/'digest.proof').stat().st_size,
                root_B=(public/'root.bin').stat().st_size,
                key_B=(public/'digest.vk').stat().st_size, **extra)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    anchor = (root/'public/root.bin').read_bytes()
    require(len(anchor)==48 and anchor==(root/'baseline/public/root.bin').read_bytes(), 'root mismatch')
    print(json.dumps(dict(baseline=results(root/'baseline', False), linked=results(root, True)), indent=2))
