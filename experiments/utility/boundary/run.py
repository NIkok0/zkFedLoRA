"""Build and execute P3.3.5 benchmarks, serially, on Linux."""
import argparse
import csv
import fcntl
import itertools
import json
import math
import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
R = ROOT / 'experiments/results/utility/boundary'
GRID = list(itertools.product([64, 128, 256], [2, 4, 8], [2, 4, 8, 16]))
MODES = ('dense', 'shared')


@contextmanager
def exclusive():
    """Coordinate all benchmark entry points within this checkout."""
    R.mkdir(exist_ok=True, parents=True)
    fd = os.open(R, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another P3.3.5 job holds the results lock.')
        yield
    finally:
        os.close(fd)


def configure():
    os.environ.setdefault('GOMAXPROCS', '4')
    os.environ.setdefault('GOMEMLIMIT', '6000MiB')
    for key in ('SCALE_SCREEN', 'SCALE_ABLATE', 'SCALE_HOLDOUT'):
        if os.getenv(key):
            raise SystemExit(f'Unset {key} before running the boundary benchmark.')


def path(shape, mode, kind='scan', folder=R):
    return folder / ('%s-%d-%d-%d-%s.json' % (kind, *shape, mode))


def positive(value):
    return math.isfinite(float(value)) and float(value) > 0


def validate_trial(row):
    if not all(positive(row[key]) for key in ('prove_ms', 'verify_ms', 'proof_bytes')):
        raise ValueError('Missing or invalid proof metrics')
    if row.get('verified', True) is not True:
        raise ValueError('Unverified proof')


def load(shape, mode, kind='scan', folder=R):
    file = path(shape, mode, kind, folder)
    data = json.loads(file.read_text())
    if tuple(data[k] for k in ('width', 'rank', 'clients', 'mode')) != (*shape, mode):
        raise ValueError(f'{file}: mismatched configuration')
    count = data['constraints']
    if count <= 0 or data['domain'] != 1 << (count - 1).bit_length():
        raise ValueError(f'{file}: invalid constraint count or FFT domain')
    if kind == 'scan':
        if not positive(data['solve_s']):
            raise ValueError(f'{file}: invalid solver time')
        return data
    if not positive(data['setup_s']) or [x['trial'] for x in data['trials']] != list(range(5)):
        raise ValueError(f'{file}: expected setup, warmup and four trials')
    for trial in data['trials']:
        validate_trial(trial)
        if folder != R and trial.get('verified') is not True:
            raise ValueError(f'{file}: missing verification status')
    if path(shape, mode).exists():
        scan = load(shape, mode)
        if any(scan[k] != data[k] for k in ('constraints', 'domain')):
            raise ValueError(f'{file}: circuit differs from the scan')
    return data


def validate_paired(file):
    shape = tuple(map(int, file.stem.split('-')[1:]))
    with file.open() as handle:
        rows = list(csv.DictReader(handle))
    expected = [(j, MODES[(j + pos) % 2]) for j in range(5) for pos in range(2)]
    if [(int(row['trial']), row['mode']) for row in rows] != expected:
        raise ValueError(f'{file}: incomplete or out-of-order paired trials')
    for row in rows:
        if tuple(int(row[k]) for k in ('width', 'rank', 'clients')) != shape:
            raise ValueError(f'{file}: configuration mismatch')
        validate_trial(row)
    return rows


def build(dst, variants=None):
    dst.mkdir(exist_ok=True, parents=True)
    overlay = dst / 'overlay.json'
    overlay.write_text(json.dumps({'Replace': {
        str(ROOT / 'proof/grid335_test.go'): str(D / 'grid_test.go')
    }}))
    if variants is None:
        variants = itertools.product([64, 128, 256], [8, 4, 2])
    for width, rank in variants:
        tags = f'zkfed_width{width} zkfed_rank{rank} zkfed_packed_statement'
        subprocess.run(['go', 'test', '-buildvcs=false', '-vet=off', '-overlay', overlay, '-tags', tags,
                        '-c', '-o', dst / f'w{width}r{rank}'], cwd=ROOT / 'proof', check=True)


def run(dst, kind, shapes, folder=R):
    for shape in shapes:
        width, rank, clients = shape
        if kind == 'prove' and folder == R:
            raise ValueError('Use a host-bound batch for separate proof timings')
        for mode in MODES:
            file = path(shape, mode, kind, folder)
            if not file.exists():
                print('start', file.name, flush=True)
                env = dict(os.environ, SCALE_CLIENTS=str(clients), MODE335=mode,
                           GRID335=str(file), PROVE335=str(int(kind == 'prove')))
                subprocess.run([dst / f'w{width}r{rank}', '-test.run=^TestGrid335$',
                                '-test.timeout=3h', '-test.v'], check=True, env=env)
            load(shape, mode, kind, folder)
            print('validated', file.name, flush=True)


def paired(dst, shape):
    width, rank, clients = shape
    target = R / ('paired-%d-%d-%d.csv' % shape)
    if target.exists():
        validate_paired(target)
        return
    with tempfile.TemporaryDirectory(dir=R) as tmp:
        subprocess.run([dst / f'w{width}r{rank}', '-test.run=^TestJointScale$',
                        '-test.timeout=3h', '-test.v'], check=True,
                       env=dict(os.environ, SCALE_CLIENTS=str(clients), SCALE_FOLDER=tmp))
        candidate = Path(tmp) / ('scale_%d_%d_%d.csv' % shape)
        staged = candidate.rename(Path(tmp) / target.name)
        validate_paired(staged)
        staged.replace(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dst', type=Path)
    parser.add_argument('action', choices=('build', 'scan', 'prove', 'paired'))
    parser.add_argument('shapes', nargs='*')
    args = parser.parse_args()
    configure()
    dst = args.dst.resolve()
    shapes = [tuple(map(int, s.split(','))) for s in args.shapes] or GRID
    with exclusive():
        if args.action == 'build':
            build(dst)
        elif args.action == 'prove':
            from server import run_batch
            for shape in shapes:
                if shape not in GRID:
                    parser.error('shape outside the P3.3.5 grid')
                run_batch(dst, shape)
        elif args.action == 'paired':
            for shape in shapes:
                paired(dst, shape)
        else:
            run(dst, args.action, shapes)
