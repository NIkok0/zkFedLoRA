"""Shared checks for the three-draw MSM and seed-boundary benchmarks."""
from hashlib import sha256
from statistics import median

from tree import require


def check_manifest(public, cases, verify):
    swaps = sorted(tuple(r[1:]) for r in verify if r[0] == 'rejected')
    require(swaps == sorted((a, b) for a in cases for b in cases if a != b), 'header swaps')
    files = ['key3.vk'] + [k + '_0.bin' for k in cases]
    pins = ''.join(f'{sha256((public / f).read_bytes()).hexdigest()}  {f}\n' for f in files).encode()
    require(pins == (public / 'pins').read_bytes(), 'manifest')
    return sha256(pins).hexdigest()


def draw_metrics(public, rows, verify, headers, case, radius):
    times, proofs = [], set()
    for j in range(3):
        name = f'{case}_{j}'
        elapsed, = [int(r[2])/1e9 for r in rows if r[:2] == ['prove', name]]
        times.append(elapsed)
        raw = (public / (name + '.bin')).read_bytes()
        require(len(raw) == 288 and headers.setdefault(case, raw) == raw and
                int.from_bytes(raw[144:192], 'big') == radius, 'statement')
        proofs.add((public / (name + '.proof')).read_bytes())
    require(len(proofs) == 3 and {len(p) for p in proofs} == {388}, 'proof encoding')
    trials = [(int(r[2]), int(r[3])) for r in verify if r[:2] == ['verify', case]]
    require([i for i, _ in trials] == list(range(30)), 'verify samples')
    return times, median(t for _, t in trials)/1e6
