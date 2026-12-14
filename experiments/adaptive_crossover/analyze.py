"""Validate paired R1CS counts, independently check selection, and tabulate crossings."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GRID = [(32, 4), (32, 8), (32, 2), (64, 8), (64, 4), (64, 2), (64, 16),
        (128, 16), (128, 8), (128, 4)]
FIELDS = 'width rank output_rank clients dense_mul gram_mul selected dense_constraints gram_constraints'.split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def expected():
    for d, r in GRID:
        for out in (r, r + 1):
            if out > 16:
                continue
            # Largest integer K with (2d+1)K < 2d^2 is d-1.
            last = (d-1-out)//r
            for n in range(max(2, last-1), min(64, last+2)+1):
                yield d, r, out, n


def check(rows):
    pairs = {}
    result = []
    for row in rows:
        d, r, out, n, dense, gram, mode, cd, cg = (
            v if k == 'selected' else int(v) for k, v in zip(FIELDS, row, strict=True))
        key = d, r, out, n
        require(key not in pairs, 'duplicate pair')
        k = n*r+out
        require(dense == d*d*(k+1) and gram == (2*d+1)*k*(k+1)//2, key)
        require(mode == ('low-rank' if k < d else 'dense'), key)
        require(min(cd, cg) > 0, key)
        chosen = cg if mode == 'low-rank' else cd
        regret = chosen/min(cd, cg)-1
        pairs[key] = cd-cg
        result.append([*row, int(chosen == min(cd, cg)), round(100*regret, 6)])
    require(set(pairs) == set(expected()), 'incomplete or unexpected sweep')
    crossings = []
    for d, r, out in sorted({key[:3] for key in pairs}):
        last = (d-1-out)//r
        gap = [pairs[d, r, out, n] for n in (last, last+1)]
        crossings.append([d, r, out, last, *gap, int(gap[0] > 0 >= gap[1])])
    return result, crossings


def archive_check():
    with (ROOT/'archive.csv').open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 16 and len({r['plan_sha256'] for r in rows}) == 16, 'archive count')
    for i, row in enumerate(rows):
        v = i % 2 == 0
        shape = (int(row['round']), row['projection'], int(row['rank']), int(row['output_rank']))
        require(shape == (i//2+1, 'v_proj' if v else 'out_proj', 5 if v and i else 4, 5 if v else 4), shape)
        require((row['clients'], row['mode'], row['bytes'], row['verified']) == ('4','low-rank','164','1'), shape)


def save(name, header, rows):
    with (ROOT/name).open('w') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)


if __name__ == '__main__':
    if len(sys.argv) == 2:
        lines = Path(sys.argv[1]).read_text().splitlines()
        require(lines.count('PASS') == len(GRID) and not any('FAIL' in s for s in lines), 'failed tests')
        rows = [s.split(',')[1:] for s in lines if s.startswith('PAIR,')]
    else:
        with (ROOT/'pairs.csv').open() as f:
            rows = [row[:len(FIELDS)] for row in list(csv.reader(f))[1:]]
    result, cross = check(rows)
    archive_check()
    save('pairs.csv', FIELDS+['optimal','regret_pct'], result)
    save('crossings.csv', 'width rank output_rank predicted_last_gram gap_at_last gap_at_next confirmed'.split(), cross)
    save('theory.csv', ['width','rank','predicted_last_gram'],
         [[d,r,(d-1)//r-1] for d in (32,64,128,256,512) for r in (2,4,8,16)])
    print('Optimal', sum(row[-2] for row in result), '/', len(result))
    print('Crossings', sum(row[-1] for row in cross), '/', len(cross))
