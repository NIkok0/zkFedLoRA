"""Reconcile public headers, per-node comparisons and specialized setup costs."""
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

from hetero_summary import CASES, CAP
from scale import seconds
from tree import log, require


def audit_nodes(root, cases):
    replay = [s.split() for s in (root/'replay.log').read_text().splitlines() if s.strip()]
    rows = [s for s in replay if s[0]=='round']
    require([(s[1],int(s[2])) for s in rows]==[(k,n) for k in cases for n in (2,3,4)],'replay')
    require(len({s[3] for s in rows})==len({s[4] for s in rows if s[2]=='2'})==1,'draws')
    inner = log(root/'inner.log','HeteroInner2105')
    setup = {int(s[1]):seconds(s[2]) for s in inner if s[0]=='setup'}
    padded, = [int(s[3]) for s in inner if s[:2]==['shape','1']]
    report = {}
    ids = [j for j in [*range(10),*range(19,24)] if j not in (4,9,23)]
    for k in cases:
        nodes = sorted((int(s[2]),int(s[3])/1e9,int(s[4])) for s in inner if s[:2]==['verified',k])
        require([i for i,_,_ in nodes]==list(range(10))+list(range(19,24)), 'nodes')
        radii = [sum(r for _,_,r in nodes[i:i+5]) for i in range(0,15,5)]
        trace = [s for s in rows if s[1]==k]
        require(all(a[5]==b[4] for a,b in zip(trace,trace[1:])), 'handoff')
        require(radii==[int(s[6]) for s in trace] and sum(radii)<=3*CAP//2,'radii')
        require(all(int(s[7])<=r*r<=CAP**2 for s,r in zip(trace,radii)),'budget')
        native = log(root/k/'native.log','Native2106')
        shape, = [list(map(int,s[2:])) for s in native if s[:2]==['shape',k]]
        width = 8+sum(map(int,k))
        require(shape[0]==width and shape[-1]==5,'shape')
        require(native.count(['rejected','retag'])==1,'rank tag')
        pairs = [(int(s[1]),int(s[2])/1e9) for s in native if s[0]=='paired']
        require([i for i,_ in pairs]==ids,'matched nodes')
        pad_s = sum(t for i,t,_ in nodes if i in ids)
        native_s = sum(t for _,t in pairs)
        root_s = sum(t for i,t,_ in nodes if i not in ids)
        cost, = [int(s[1])/1e9 for s in native if s[0]=='setup']
        report[k] = dict(K=width,gram_pairs=width*(width+1)//2,secret=shape[2],
                         constraints=shape[1],constraint_drop_pct=100*(1-shape[1]/padded),
                         specialized_setup_s=cost,padded_groups_s=pad_s,native_groups_s=native_s,
                         group_drop_pct=100*(1-native_s/pad_s),root_s=root_s,radii=radii)
    log(root/'arithmetic.log','MenuArithmetic2106')
    boundary = log(root/'boundary.log','Boundary2106')
    require([(s[1],int(s[2])) for s in boundary if s[0]=='boundary']==
            [(k,n) for k in cases for n in (2,3,4)],'boundary tests')
    return report, setup, padded, boundary


def outer_rows(root,mode):
    if not (root/'joint.log').exists():
        return log(root/mode/'outer.log','Window2101')
    active = None
    rows = []
    for r in log(root/'joint.log','Window2101'):
        if r[0]=='arm':
            active = r[1]
        elif active==mode:
            rows.append(r)
    return rows


def audit_outer(root, cases, report, setup, modes, shared_setup=None, anchor=False, batched=False):
    headers = {}
    schemes = {}
    for mode in modes:
        d = root/mode
        public = d/'public'
        names = ['key3.vk']+[f'{k}_0.bin' for k in cases]
        pins = ''.join(f'{hashlib.sha256((public/f).read_bytes()).hexdigest()}  {f}\n'
                       for f in names).encode()
        require(pins==(public/'pins').read_bytes(),'pins')
        outer = outer_rows(root,mode)
        verify = log(d/'verify.log','HeteroVerify2105')
        checks = ['honest','cross-panel'] if mode in ('padded','shared','full','hybrid') else ['honest','wrong-key','out-of-range','cross-panel']
        if anchor and mode in ('shared','hybrid'):
            checks.insert(1,'alternate-start')
            if batched:
                checks.insert(2,'wrong-opening')
        if 'spread' in modes:
            checks=['honest','alternate-start']
            if mode!='full':
                checks.append('wrong-opening')
            checks+=['wrong-round-0','wrong-start-0','wrong-round-3','wrong-start-3','cross-panel']
        require([s[1] for s in outer if s[0]=='checked']==checks*len(cases),'controls')
        require(sorted((s[1],s[2]) for s in verify if s[0]=='rejected')==
                sorted((k,j) for k in cases for j in cases if k!=j),'headers')
        shape, = [list(map(int,s[1:])) for s in outer if s[0]=='shape']
        require(shape[0]==3 and shape[2]==1<<(shape[1]+6).bit_length(),'domain')
        outer_setup, = [int(s[1])/1e9 for s in outer if s[0]=='setup']
        all_times = []
        for k,v in report.items():
            times, packets = [], []
            for rep in range(3):
                name = f'{k}_{rep}'
                ns, = [int(s[2]) for s in outer if s[:2]==['prove',name]]
                times.append(ns/1e9)
                packets.append((public/f'{name}.proof').read_bytes())
                b = (public/f'{name}.bin').read_bytes()
                require(len(b)==288 and headers.setdefault(k,b)==b,'statement mismatch')
                require(int.from_bytes(b[144:192],'big')==sum(v['radii']),'radius pin')
            all_times.extend(times)
            require(len(set(packets))==3 and len(set(map(len,packets)))==1,'randomization')
            trials = [(int(s[2]),int(s[3])) for s in verify if s[:2]==['verify',k]]
            require([i for i,_ in trials]==list(range(30)), 'trials')
            v[mode] = dict(outer_s=times,outer_median_s=median(times),
                           serial_s=v[{'padded':'padded_groups_s','full':'full_groups_s','shared':'shared_groups_s','bucket':'bucket_groups_s','hybrid':'hybrid_groups_s','spread':'spread_groups_s'}.get(mode,'native_groups_s')]+v['root_s']+median(times),
                           verify_ms=median(t for _,t in trials)/1e6,proof_B=len(packets[0]))
        schemes[mode] = dict(pin=hashlib.sha256(pins).hexdigest(),outer_constraints=shape[1],
                             fft=shape[2],outer_setup_s=outer_setup,outer_median_s=median(all_times),
                             inner_setup_s=setup[5]+(setup[1] if mode in ('padded','full') else
                             setup[1]+shared_setup if mode in ('hybrid','spread') else
                             shared_setup if mode in ('shared','bucket') else
                             sum(v['specialized_setup_s'] for v in report.values())))
    return schemes


def audit(root):
    report, setup, padded, _ = audit_nodes(root, CASES)
    schemes = audit_outer(root, CASES, report, setup, ('padded','native','folded'))
    for v in report.values():
        for mode in ('native','folded'):
            v[mode]['serial_drop_pct'] = 100*(1-v[mode]['serial_s']/v['padded']['serial_s'])
    return dict(seed=27602,padded_constraints=padded,padded_gram_pairs=820,schemes=schemes,cases=report)


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
