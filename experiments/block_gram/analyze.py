"""Validate complete independent-worker runs and report paired comparisons."""
import csv
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
HEADER = ('clients mode run trial seed sse constraints domain proof_bytes prove_us '
          'verify_us load_peak_kib peak_kib').split()
MODES = ['low-rank','block-gram:8','block-gram:16','dense']


def require(ok, why):
    if not ok:
        raise ValueError(why)


def parse(log):
    rows = []
    pending = []
    for line in log.splitlines():
        if line.startswith('BLOCK,'):
            pending.append(dict(zip(HEADER,line.split(',')[1:],strict=True)))
        if 'FAIL' in line:
            raise ValueError(line)
        if line == 'PASS':
            require(len(pending)==3, 'incomplete worker')
            rows.extend(pending)
            pending = []
    require(not pending, 'unfinished worker')
    return rows


def validate(rows):
    expected = [(n,mode,run,t) for n in (8,16) for run in (1,2)
                for mode in (MODES if run==1 else MODES[::-1]) for t in (1,2,3)]
    require(len(rows)==len(expected),'wrong trial count')
    lookup = {}
    sse = {}
    configs = {}
    for row,key in zip(rows,expected):
        x = {k:(row[k] if k=='mode' else int(row[k])) for k in HEADER}
        n,m,r,t = key
        require((x['clients'],x['mode'],x['run'],x['trial']) == key,key)
        require(x['seed']==27400+r*10+t and x['sse']==sse.setdefault((n,r,t),x['sse']),key)
        require(all(x[k]>0 for k in HEADER if k!='mode'),key)
        require(x['proof_bytes']==164 and x['domain']==1<<(x['constraints']-1).bit_length(),key)
        require(x['constraints']==configs.setdefault((n,m),x['constraints']),key)
        prev = lookup.get((n,m,r,t-1),x)
        require(x['load_peak_kib']==prev['load_peak_kib'] and
                x['peak_kib']>=x['load_peak_kib'],key)
        lookup[key] = x
    return lookup


def summarize(rows):
    data = validate(rows)
    for n in (8,16):
        for mode in MODES:
            def trials(m):
                return [data[n,m,r,t] for r in (1,2) for t in (1,2,3)]
            group,base = trials(mode),trials('low-rank')
            def process_peaks(seq):
                return [max(x['peak_kib'] for x in seq if x['run']==r) for r in (1,2)]
            peaks = process_peaks(group)
            ref = process_peaks(base)
            yield dict(clients=n,mode=mode,constraints=group[0]['constraints'],
                       domain=group[0]['domain'],proof_bytes=group[0]['proof_bytes'],
                       peak1_mib=round(peaks[0]/1024,2),peak2_mib=round(peaks[1]/1024,2),
                       peak_mib=round(median(peaks)/1024,2),
                       saved_pct=round(100*(1-median(peaks)/median(ref)),3),
                       prove_ms=median(x['prove_us'] for x in group)/1000,
                       verify_ms=median(x['verify_us'] for x in group)/1000,
                       paired_speedup=round(median(b['prove_us']/x['prove_us']
                                                   for x,b in zip(group,base)),4),
                       faster=sum(x['prove_us']<b['prove_us'] for x,b in zip(group,base)))


def write(path, rows):
    with (ROOT/path).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    if len(sys.argv)>1:
        raw=parse(Path(sys.argv[1]).read_text())
    else:
        with (ROOT/'trials.csv').open() as f:
            raw=list(csv.DictReader(f))
    summary=list(summarize(raw))
    if len(sys.argv)>1:
        write('trials.csv',raw)
    write('summary.csv',summary)
    print((ROOT/'summary.csv').read_text())
