"""Profile the five measured seven-round layouts and replay budget choices."""
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

from tree import log, require

PLANS = ('1111111', '2221', '421', '43', '7')
STARTS = {1: range(7), 2: (0,2,4), 3: (4,), 4: (0,), 7: (0,)}
R = (16 << 32)//500


def choose(profiles, gib, cold=False, margin=0):
    """Select on the first draw. Report the other draws without refitting."""
    eligible = {p:v for p,v in profiles.items() if (1+margin)*v['peak_KiB'] <= gib*2**20}
    if not eligible:
        return None

    def score(p, i):
        v = eligible[p]
        return v['samples_s'][i] + (v['setup_s'] if cold else 0)

    plan = min(eligible, key=lambda p:(score(p,0), eligible[p]['wire_B']))
    def heldout(p):
        return median(score(p,i) for i in (1,2))
    best = min(eligible, key=heldout)
    return dict(plan=plan, heldout_s=heldout(plan), best_heldout=best,
                regret_pct=100*(heldout(plan)/heldout(best)-1))


def audit(root):
    public = root/'public'
    names = [f'key{n}.vk' for n in STARTS] + ['s7_o0_r0.bin']
    pins = ''.join(f'{hashlib.sha256((public/name).read_bytes()).hexdigest()}  {name}\n'
                   for name in names).encode()
    require((public/'pins').read_bytes()==pins, 'manifest')
    starts = [r for r in (root/'replay.log').read_text().splitlines() if r.startswith('checked start')]
    require(starts==[f'checked start {i} 4 groups' for i in range(2,9)], 'replay')
    inner = log(root/'inner.log','StateInner210')
    nodes = sorted((int(r[1]),int(r[4])) for r in inner if r[0]=='verified')
    require([i for i,_ in nodes]==list(range(44)), 'inner proofs')
    honest = nodes[:10]+nodes[19:]
    radii = [sum(v for _,v in honest[i:i+5]) for i in range(0,35,5)]
    require(max(radii)<=R and sum(radii)<=7*R//2, 'radius')
    spans, times, sizes, headers = {}, {}, {}, {}
    for n,offsets in STARTS.items():
        rows = log(root/f'span{n}.log','Window2101')
        shape, = [list(map(int,r[1:])) for r in rows if r[0]=='shape']
        require(shape[0]==n and shape[2]==1 << (shape[1]+6).bit_length(), 'FFT')
        cases = ['honest'] + (['rollback','repeat','skip'] if n>1 else [])
        require([r[1] for r in rows if r[0]=='checked']==cases+(['budget'] if n==2 else []), 'solver')
        setup, = [int(r[1])/1e9 for r in rows if r[0]=='setup']
        samples = [r for r in rows if r[0]=='prove']
        labels = [f's{n}_o{off}_r{rep}' for off in offsets for rep in range(3)]
        require(sorted(r[1] for r in samples)==sorted(labels), 'proof set')
        spans[n] = dict(constraints=shape[1], fft=shape[2], setup_s=setup,
                        peak_KiB=max(int(r[3]) for r in samples))
        require(spans[n]['peak_KiB']>0 and setup>0, 'resource metrics')
        for _,label,ns,_ in samples:
            times[label] = int(ns)/1e9
            raw = (public/(label+'.bin')).read_bytes()
            require(len(raw)==288 and times[label]>0, 'encoding or timing')
            headers[label] = [int.from_bytes(raw[i:i+48],'big') for i in range(0,288,48)]
            sizes[label] = len(raw)+(public/(label+'.proof')).stat().st_size
    frames = [headers[f's1_o{i}_r0'] for i in range(7)]
    for i,h in enumerate(frames):
        require((h[1],h[4])==(frames[i-1][2],frames[i-1][5]) if i else h[4]==0, 'handoff')
    for n,offsets in STARTS.items():
        for off in offsets:
            end = off+n-1
            total = sum(radii[off:end+1])
            require(total<=(R if n==1 else n*R//2), 'window budget')
            expected = [2+off,frames[off][1],frames[end][2],total,frames[off][4],frames[end][5]]
            for rep in range(3):
                require(headers[f's{n}_o{off}_r{rep}']==expected, 'header')
    verify = log(root/'verify.log','Mixed2102')
    plans = {}
    for plan in PLANS:
        require([r[2] for r in verify if r[:2]==['verified',plan]]==list('012'), 'chain set')
        controls = 'truncate extend anchor trailing tamper substitute'.split()
        if len(plan)>1:
            controls += 'repeat state digest swap'.split()
        require([r[2] for r in verify if r[:2]==['rejected',plan]]==controls, 'controls')
        latencies = [(int(r[2]),int(r[3])) for r in verify if r[:2]==['verify',plan]]
        require([i for i,_ in latencies]==list(range(30)) and min(v for _,v in latencies)>0, 'verification')
        lengths = list(map(int,plan))
        require(sum(lengths)==7, 'coverage')
        samples, wire = [], []
        for rep in range(3):
            labels = [f's{n}_o{sum(lengths[:i])}_r{rep}' for i,n in enumerate(lengths)]
            samples.append(sum(times[k] for k in labels))
            wire.append(sum(sizes[k] for k in labels))
        require(len(set(wire))==1, 'wire size')
        plans[plan] = dict(samples_s=samples, median_s=median(samples), wire_B=wire[0],
                           verify_ms=median(v for _,v in latencies)/1e6,
                           peak_KiB=max(spans[n]['peak_KiB'] for n in lengths),
                           setup_s=sum(spans[n]['setup_s'] for n in set(lengths)))
    choices = {gib:dict(warm=choose(plans,gib), cold=choose(plans,gib,True),
                        warm_margin10=choose(plans,gib,margin=.1))
               for gib in (1,1.5,2,3,4,6,8)}
    return dict(pin_sha256=hashlib.sha256(pins).hexdigest(), radii=radii, spans=spans,
                layouts=plans, choices_GiB=choices, proofs=len(times),
                rejected=sum(r[0]=='rejected' for r in verify))


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
