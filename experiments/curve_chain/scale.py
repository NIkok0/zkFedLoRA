"""Summarize matched prefixes. All timing inputs come from local test logs."""
import csv
import json
import math
import re
import sys
from pathlib import Path
from statistics import median


def seconds(token):
    match = re.fullmatch(r'(?:(\d+)m)?(\d+(?:\.\d+)?)(ms|µs|ns|s)', token)
    if not match:
        raise ValueError(token)
    minutes, scalar, unit = match.groups()
    return 60 * int(minutes or 0) + float(scalar) * {'s':1, 'ms':1e-3, 'µs':1e-6, 'ns':1e-9}[unit]


def logs(path, test):
    text = path.read_text()
    if f'--- PASS: Test{test}292 ' not in text:
        raise ValueError(path)
    return [line.split() for line in text.splitlines() if line.strip()]


def summarize(root, n, filename="bench.log"):
    folder = root / str(n)
    auth = json.loads((root / 'auth.json').read_text())
    if len(auth) != 32 or len(set(auth)) != 32 or json.loads((folder / 'auth.json').read_text()) != auth[:n]:
        raise ValueError('prefix')
    outer = logs(folder / 'outer.log', 'Outer')
    bench = logs(folder / filename, 'Verify')
    logs(folder / 'verify.log', 'Verify')
    pairs = [tuple(map(int, row[1:])) for row in bench if row[0] == 'PAIR']
    if [i for i, x, y in pairs if x > 0 and y > 0] != list(range(50)):
        raise ValueError('incomplete benchmark')
    direct = [x / 1e6 for _, x, y in pairs]
    recursive = [y / 1e6 for _, x, y in pairs]
    savings = [(x - y) / 1e6 for _, x, y in pairs]
    prove = [seconds(row[1]) for row in outer if row[0] == 'prove']
    constraints, = [int(row[2]) for row in outer if row[:2] == ['outer','constraints'] and int(row[4]) == n]
    setup, = [seconds(row[1]) for row in outer if row[0] == 'setup']
    payload, = [tuple(map(int,row[1:])) for row in bench if row[0] == 'payload']
    if len(prove) != 3 or payload != (sum((root / f'inner{i}.proof').stat().st_size for i in range(n)),
                                      (folder / 'public/outer.proof').stat().st_size):
        raise ValueError('proof count or size')
    saved = median(savings)
    return dict(n=n, constraints=constraints, setup_s=setup, prove_s=median(prove),
                peak_KiB=max(int(row[-1]) for row in outer if 'peakKiB' in row),
                direct_B=payload[0], recursive_B=payload[1],
                auth_B=(folder / 'auth.json').stat().st_size,
                direct_vk_B=(root / 'inner.vk').stat().st_size,
                recursive_vk_B=(folder / 'public/outer.vk').stat().st_size,
                direct_ms=median(direct), recursive_ms=median(recursive),
                direct_p95_ms=sorted(direct)[47], recursive_p95_ms=sorted(recursive)[47],
                paired_speedup=median(x/y for _, x, y in pairs),
                wins=sum(t > 0 for t in savings), paired_saved_ms=saved,
                break_even_checks=math.ceil(1000*median(prove)/saved) if saved > 0 else 'NA')


if __name__ == '__main__':
    root = Path(sys.argv[1])
    logs(root/'inner.log', 'Inner')
    filename = "reverse.log" if sys.argv[2:] == ["--reverse"] else "bench.log"
    rows = [summarize(root, n, filename) for n in (1,2,3,4,8,16,32)]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
