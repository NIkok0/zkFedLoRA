"""Audit P3.2.12 public inputs, timing pairs and per-version reuse."""
from math import isfinite
from pathlib import Path
from statistics import median
import sys

from activation_stats import records, BASE
from analyze import save

MODES = ('public','cached','private')


def audit(rows):
    expected = {(int(x['round']),x['layer']):x for x in records(BASE/'activation_fixed.csv')}
    seen,versions,reverse = {},{},{}
    for r in rows:
        n,k,mode = int(r['round']),r['layer'],r['mode']
        key = n,k,mode
        if (n,k) not in expected or key in seen or mode not in MODES:
            raise ValueError(key)
        ref = expected[n,k]
        private = mode=='private'
        hit = mode=='cached' and k=='v' and n>1
        size = 32 if private or hit else 513*32
        if (r['rank']!=ref['capacity'] or int(r['metric_bytes'])!=size or
            int(r['public_fields'])!=(2 if private else 514) or
            int(r['proof_bytes'])!=196 or int(r['constraints'])<=0 or
            not all(isfinite(float(r[t])) and float(r[t])>0 for t in ('prove_ms','verify_ms'))):
            raise ValueError(key)
        digest = r['commitment']
        if private:
            version = (k,ref['metric_hash'])
            if (len(bytes.fromhex(digest))!=32 or versions.setdefault(version,digest)!=digest or
                reverse.setdefault(digest,version)!=version):
                raise ValueError('calibration mismatch')
        elif digest:
            raise ValueError('unexpected commitment')
        seen[key] = r
    if len(versions)!=33 or len(seen)!=192:
        raise ValueError('incomplete run')
    for n,k in expected:
        for field in ('rank','constraints','prove_ms','proof_bytes'):
            if seen[n,k,'public'][field]!=seen[n,k,'cached'][field]:
                raise ValueError('cache must reuse proof')
    return seen


def summarize(rows):
    data = audit(rows)
    for cap in (5,6,0):
        for mode in MODES:
            group = [r for (_,_,m),r in data.items() if m==mode and (not cap or int(r['rank'])==cap)]
            counts = {int(r['constraints']) for r in group}
            if cap and len(counts)!=1:
                raise ValueError('inconsistent circuit size')
            yield (cap or 'all',mode,len(group),next(iter(counts)) if cap else '',
                   *(sum(int(r[f]) for r in group) for f in ('metric_bytes','proof_bytes')),
                   *(median(float(r[f]) for r in group) for f in ('prove_ms','verify_ms')),
                   *(sum(float(r[f]) for r in group)/1000 for f in ('prove_ms','verify_ms')))


if __name__=='__main__':
    path = Path(sys.argv[1])
    rows = records(path/'sketch_r5.csv')+records(path/'sketch_r6.csv')
    results = list(summarize(rows))
    save(path,'sketch.csv',list(rows[0]),[list(r.values()) for r in sorted(rows,key=lambda r:(int(r['round']),r['layer'],r['mode']))])
    save(path,'sketch_summary.csv','rank mode count constraints metric_bytes proof_bytes median_prove_ms median_verify_ms total_prove_s total_verify_s'.split(),results)
