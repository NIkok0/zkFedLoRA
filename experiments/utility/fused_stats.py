"""Reconcile timed gnark calls with verified proofs. Merge overlapping MSM spans."""
from pathlib import Path
from statistics import median
import sys
import numpy as np

from activation_stats import BASE,records
from analyze import save

ARMS = ('public','private','public_joint','private_joint')
CONTROLS = ('lower','upper')
METRICS = ('prove_ms','verify_ms','compute_h_ms','msm_union_ms','z_ms')
KEY = ('round','layer','rank','mode')


def union(intervals):
    right = total = 0
    for a,b in sorted(intervals):
        if b<=a:
            raise ValueError('invalid interval')
        total += max(0,b-max(a,right))
        right = max(right,b)
    return total


def collect(folder):
    rows = []
    for rank in (5,6):
        timings = {}
        for line in (folder/f'r{rank}.log').read_text().splitlines():
            if line.startswith('BEGIN,'):
                key = tuple(line.split(',')[1:])
                if key in timings:
                    raise ValueError(key)
                timings[key] = []
            if line.startswith('PHASE,'):
                _,name,n,t,d = line.split(',')
                timings[key].append((name,int(n),int(t),int(d)))
        for r in records(folder/f'fused_r{rank}.csv'):
            phases = timings.pop(tuple(r[k] for k in KEY))
            domain = int(r['domain'])
            h, = [d for name,n,t,d in phases if name=='computeH' and n==domain]
            msm = [(t,t+d) for name,n,t,d in phases if name.startswith('multiExp')]
            if len(phases)!=6 or len(msm)!=5:
                raise ValueError(phases)
            z, = [d for name,n,t,d in phases if name=='multiExpG1' and n==domain-1]
            r.update(compute_h_ms=h/1e6,msm_union_ms=union(msm)/1e6,z_ms=z/1e6,
                     msm_points=sum(n for name,n,t,d in phases if name.startswith('multiExp')))
            rows.append(r)
        if timings:
            raise ValueError('unmatched timings')
    return rows


def audit(rows):
    expected = {}
    count = 0
    for row in records(BASE/'activation_fixed.csv'):
        cap = int(row['capacity'])
        modes = ARMS
        if cap==5:
            if count<8:
                modes += CONTROLS
            count += 1
        expected[int(row['round']),row['layer']] = cap,modes
    seen,versions,reverse = set(),{},{}
    for r in rows:
        n,k,m = int(r['round']),r['layer'],r['mode']
        cap,modes = expected[n,k]
        if (n,k,m) in seen or m not in modes or int(r['rank'])!=cap:
            raise ValueError('unexpected sample')
        seen.add((n,k,m))
        private = m.startswith('private') or m in CONTROLS
        c = int(r['constraints'])
        if (c<=0 or int(r['domain'])!=1<<(c-1).bit_length() or
            (m in CONTROLS and c!=262144+int(m=='upper')) or
            (m=='private_joint' and cap==5 and c>262144) or
            int(r['public_fields'])!=(2 if private else 514) or int(r['proof_bytes'])!=196 or
            int(r['msm_points'])<int(r['domain']) or
            not all(0<float(r[f])<np.inf for f in METRICS) or
            float(r['z_ms'])>float(r['msm_union_ms']) or
            max(float(r['compute_h_ms']),float(r['msm_union_ms']))>float(r['prove_ms'])):
            raise ValueError((n,k,m))
        version = n if k=='out' else 0
        h = r['commitment']
        if private:
            if (len(bytes.fromhex(h))!=32 or versions.setdefault(version,h)!=h or
                reverse.setdefault(h,version)!=version):
                raise ValueError('wrong calibration')
        elif h:
            raise ValueError('unexpected private field')
    if len(seen)!=272 or len(versions)!=33:
        raise ValueError('incomplete experiment')


def tables(rows):
    audit(rows)
    for cap in (5,6,0):
        for m in ARMS+(CONTROLS if cap==5 else ()):
            panel = [r for r in rows if r['mode']==m and (not cap or int(r['rank'])==cap)]
            settings = {(r['constraints'],r['domain'],r['msm_points']) for r in panel}
            if cap and len(settings)!=1:
                raise ValueError('circuit metadata')
            yield (cap or 'all',m,len(panel),*(next(iter(settings)) if cap else ('','','')),
                   *(median(float(r[f]) for r in panel) for f in METRICS),
                   *(sum(float(r[f]) for r in panel)/1000 for f in METRICS[:2]))


if __name__=='__main__':
    path = Path(sys.argv[1])
    rows = collect(path)
    summaries = list(tables(rows))
    save(path,'fused.csv',list(rows[0]),[list(r.values()) for r in rows])
    save(path,'fused_summary.csv',['rank','mode','samples','constraints','domain','msm_points',
         *('median_'+f for f in METRICS),'total_prove_s','total_verify_s'],summaries)
