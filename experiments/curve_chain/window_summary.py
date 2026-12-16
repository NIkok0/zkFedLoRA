"""Audit public P2.10.1 logs and matched prefixes without private inputs."""
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

from scale import seconds
from tree import log, require


def audit(root):
    public = root / 'public'
    names = ['key1.vk', 'key2.vk', 'key4.vk', 'key7.vk',
             'mono2.bin', 'mono4.bin', 'mono7.bin']
    manifest = ''.join(f'{hashlib.sha256((public/name).read_bytes()).hexdigest()}  {name}\n'
                       for name in names).encode()
    require(manifest == (public/'pins').read_bytes(), 'pins')
    replay = (root/'replay.log').read_text().splitlines()
    require([s for s in replay if s.startswith('checked start')] ==
            [f'checked start {i} 4 groups' for i in range(2, 9)], 'start states')
    inner = log(root/'inner.log', 'StateInner210')
    nodes = sorted((int(r[1]), seconds(r[2]), int(r[4])) for r in inner if r[0]=='verified')
    require([r[0] for r in nodes] == list(range(44)), 'nodes')
    require([r[-1] for r in inner if r[0]=='rejected']==['0','4'], 'inner controls')
    honest = nodes[:10] + nodes[19:]
    radii = [sum(x[2] for x in honest[i:i+5]) for i in range(0,35,5)]
    cap = (16 << 32)//500
    inflated = radii[0] - nodes[4][2] + nodes[18][2]
    require(max(radii) <= cap and inflated <= cap < inflated + radii[1], 'budget')
    verify = log(root/'verify.log', 'VerifyWindow2101')
    controls = 'rollback repeat skip swap truncate trailing transcript tamper'.split()
    spans = {}
    for n in (1,2,4,7):
        rows = log(root/f'span{n}.log', 'Window2101')
        shape, = [list(map(int,r[1:])) for r in rows if r[0]=='shape']
        require(shape[0]==n and shape[2]==1 << (shape[1]+6).bit_length(), 'domain')
        expected = ['honest'] + (['rollback','repeat','skip'] if n>1 else [])
        if n==2:
            expected.append('budget')
        require([r[1] for r in rows if r[0]=='checked']==expected, 'solver')
        samples = [r for r in rows if r[0]=='prove']
        windows = [f'w{i}' for i in range(7)]
        labels = windows[:1]+['rollback']+windows[1:] if n==1 else [f'mono{n}']
        require([r[1] for r in samples]==labels, 'samples')
        setup, = [int(r[1])/1e9 for r in rows if r[0]=='setup']
        spans[n] = dict(constraints=shape[1], fft=shape[2], setup_s=setup,
                        prove_s={r[1]:int(r[2])/1e9 for r in samples},
                        peak_KiB=max(int(r[-1]) for r in samples),
                        vk_B=(public/f'key{n}.vk').stat().st_size)
    def header(label):
        b = (public/f'{label}.bin').read_bytes()
        require(len(b)==288, 'header')
        return [int.from_bytes(b[i:i+48],'big') for i in range(0,288,48)]
    def wire(labels):
        return sum((public/f'{label}.{suffix}').stat().st_size
                   for label in labels for suffix in ('bin','proof'))
    frames = [header(w) for w in windows]
    for i,h in enumerate(frames):
        require(h[0]==2+i and h[3]==radii[i], 'ordering')
        require((h[1],h[4])==(frames[i-1][2],frames[i-1][5]) if i else h[4]==0, 'join')
    require(header('rollback')[1]!=frames[0][2], 'stale state')
    prefixes = {}
    for n in (2,4,7):
        mono = f'mono{n}'
        total = sum(radii[:n])
        require(total<=n*cap//2 and header(mono)==
                [2,frames[0][1],frames[n-1][2],total,0,frames[n-1][5]], 'anchor')
        require([r[2] for r in verify if r[:2]==['rejected',str(n)]]==controls, 'controls')
        def latency(split):
            ns = [int(r[3]) for r in verify if r[:3]==['verify',str(n),str(split).lower()]]
            require(len(ns)==20 and min(ns)>0, 'verification')
            return median(ns)/1e6
        prefixes[n] = dict(radius=total, cap=n*cap//2,
                           common_inner_s=sum(x[1] for x in honest[:5*n]),
                           mono_s=spans[n]['prove_s'][mono],
                           split_s=sum(spans[1]['prove_s'][w] for w in windows[:n]),
                           mono_verify_ms=latency(False), split_verify_ms=latency(True),
                           mono_B=wire([mono]), split_B=wire(windows[:n]))
    return dict(pin_sha256=hashlib.sha256(manifest).hexdigest(), verified_nodes=len(nodes),
                radii=radii, spans=spans, prefixes=prefixes, rejected_per_prefix=controls)


if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
