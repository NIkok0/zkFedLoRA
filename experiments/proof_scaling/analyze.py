"""Validate a complete sweep before exporting any tables. No external packages."""
import csv
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
FIELDS = {
    'MATRIX': 'tokens width rank capacity trial position mode bytes commit_us prove_us verify_us',
    'MASK': 'tokens width rank trial elements bytes prove_us verify_us',
    'AGG': 'clients mode trial sse constraints bytes setup_ms prove_us verify_us',
    'FULL': 'width trial position mode statement constraints public setup_ms matrix_bytes bytes linked_us arithmetic_us prove_us verify_us',
    'CROSS': 'clients dense gram',
}
SHAPES = {(8, d, 4) for d in (64, 128, 256, 512)} | {
    (8, 64, r) for r in (2, 5, 8, 16)} | {(n, 64, 4) for n in (16, 32, 64)}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(logs):
    rows = {k: [] for k in FIELDS}
    if logs:
        for path in logs:
            lines = Path(path).read_text().splitlines()
            require('PASS' in lines and 'FAIL' not in lines, path)
            for key, *values in csv.reader(line for line in lines if line.strip()):
                if key in rows:
                    rows[key].append(dict(zip(FIELDS[key].split(), values, strict=True)))
    else:
        for key in rows:
            with (ROOT / (key.lower() + '.csv')).open() as f:
                rows[key] = list(csv.DictReader(f))
    for key, group in rows.items():
        for row in group:
            for col in FIELDS[key].split():
                if col not in ('mode', 'statement'):
                    row[col] = int(row[col])
                    if col != 'position':
                        require(row[col] > 0, (key, col))
    return rows


def one(rows, col):
    values = {r[col] for r in rows}
    require(len(values) == 1, col)
    return values.pop()


def summarize(data):
    summary = []
    for kind, shapes, dims in [('MATRIX', sorted(SHAPES), 'tokens width rank'),
                               ('FULL', [(64,), (128,)], 'width'),
                               ('AGG', [(2,), (4,), (8,), (16,)], 'clients')]:
        agg = kind == 'AGG'
        trials = 3 if agg else 4
        modes = ('dense', 'low-rank') if agg else ('0', '1')
        require(len(data[kind]) == len(shapes)*trials*2, kind)
        for shape in shapes:
            def matches(r):
                return tuple(r[k] for k in dims.split()) == shape
            group = [r for r in data[kind] if matches(r)]
            pairs = []
            for trial in range(1, trials+1):
                pair = [next(r for r in group if r['trial'] == trial and r['mode'] == mode)
                        for mode in modes]
                one(pair, dict(AGG='sse', FULL='statement', MATRIX='commit_us')[kind])
                if not agg:
                    require([r['position'] for r in pair] == [trial % 2, 1-trial % 2], shape)
                pairs.append(pair)
            a, b = zip(*pairs)
            if kind == 'MATRIX':
                n, d, r = shape
                capacity = 1 << (r-1).bit_length()
                require(one(group, 'capacity') == capacity, shape)
                masks = [m for m in data['MASK'] if matches(m)]
                require(sorted(m['trial'] for m in masks) == [1, 2, 3, 4], shape)
                require(one(masks, 'elements') == max(n, capacity)*d, shape)
                one(masks, 'bytes')
            elif agg:
                require(one(group, 'bytes') == 164, shape)
                require((one(a, 'constraints') > one(b, 'constraints')) == (shape[0] < 15), shape)
            else:
                d, = shape
                one(group, 'constraints')
                require(len({x['statement'] for x in a}) == trials, shape)
                mask = one([m for m in data['MASK'] if (m['tokens'], m['width'], m['rank']) == (8,d,4)], 'bytes')
                for idx, side in enumerate((a,b)):
                    matrix = one([m for m in data['MATRIX'] if (m['tokens'],m['width'],m['rank'],m['mode']) == (8,d,4,str(idx))], 'bytes')
                    require(one(side,'matrix_bytes') == matrix, shape)
                    require(one(side,'bytes') == 428 + matrix + 164 + (mask if idx else 32*(8*d+1)), shape)
            def prove(row):
                return row['prove_us'] + row.get('commit_us', 0)
            entry = dict(stage=kind, shape='x'.join(map(str,shape)), pairs=trials)
            for label, side in [('base',a), ('alt',b)]:
                entry[label+'_bytes'] = one(side,'bytes')
                entry[label+'_constraints'] = '' if kind == 'MATRIX' else one(side,'constraints')
                entry[label+'_prove_ms'] = median(map(prove,side))/1000
                entry[label+'_verify_ms'] = median(x['verify_us'] for x in side)/1000
            entry['paired_prove_ratio'] = round(median(prove(x)/prove(y) for x,y in pairs),4)
            entry['paired_verify_ratio'] = round(median(x['verify_us']/y['verify_us'] for x,y in pairs),4)
            entry['alt_faster_trials'] = sum(prove(x)>prove(y) for x,y in pairs)
            summary.append(entry)
    require(len(data['MASK']) == 44, 'MASK')
    require(sorted(x['clients'] for x in data['CROSS']) == [14,15], 'CROSS')
    for x in data['CROSS']:
        require((x['dense']-x['gram'])*(15-x['clients']-0.5)>0, 'transition')
    return summary


def save(name, rows):
    with (ROOT / (name+'.csv')).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    data = read(sys.argv[1:])
    summary = summarize(data)
    if sys.argv[1:]:
        for key, rows in data.items():
            save(key.lower(), rows)
    save('summary', summary)
    print((ROOT/'summary.csv').read_text())
