"""Audit the FFT boundary experiment using only logs and public outputs."""
import json
import sys
from pathlib import Path
from statistics import median

from tree import log, require
from scale import seconds


def audit(folder):
    outer = log(folder/'outer.log', 'Tree295')
    log(folder/'verify.log', 'Verify294')
    cases = ['disconnect','wrong-weight','over-budget','duplicate','cross-round']
    seen = [(r[0],r[-1]) for r in outer if r[1:3]==['recomputed-root','accepted']]
    require(seen == [(case,b) for b in ('true','false') for case in cases], 'controls')
    require('rejected six metadata mutations' in (folder/'outer.log').read_text(), 'metadata')
    counts = [(r[1],int(r[3])) for r in outer if r[0]=='ablate' and r[4:]==['public','1']]
    require([x for x,_ in counts]==['true','false'], 'public shape')
    n = counts[-1][1]
    setup, = [seconds(r[1]) for r in outer if r[0]=='setup']
    times = [seconds(r[1]) for r in outer if r[0]=='prove']
    require(len(times)==5, 'proving samples')
    public = folder/'public'
    return dict(constraints=n, fft_size=1<<(n-1).bit_length(),
                setup_s=setup, prove_s=times, median_s=median(times),
                peak_KiB=max(int(r[-1]) for r in outer if 'peakKiB' in r),
                proof_B=(public/'digest.proof').stat().st_size,
                root_B=(public/'root.bin').stat().st_size,
                vk_B=(public/'digest.vk').stat().st_size)


if __name__=='__main__':
    root=Path(sys.argv[1])
    modes=['generic','folded','low','high']
    anchors={(root/m/'public/root.bin').read_bytes() for m in modes}
    require(len(anchors)==1 and len(next(iter(anchors)))==48, 'anchor mismatch')
    rows={m:audit(root/m) for m in modes}
    require(rows['low']['constraints']==262144 and rows['high']['constraints']==262145, 'boundary')
    require(rows['folded']['constraints']<=262144<rows['generic']['constraints'], 'crossing')
    print(json.dumps(rows,indent=2))
