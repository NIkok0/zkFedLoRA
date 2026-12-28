"""Serial, same-host Groth16 repeats with isolated checkpoints."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import tempfile

from report import report
from run import GRID, MODES, R, build, configure, exclusive, load, path, run


def host_tag():
    # Keep hostnames and machine identifiers out of published files.
    identity = Path('/etc/machine-id')
    value = identity.read_text().strip() if identity.exists() else ''
    return hashlib.sha256((value + ':' + platform.node()).encode()).hexdigest()[:20]


def manifest(binary, shape):
    cpu = next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text()
                .splitlines() if line.startswith('model name')), platform.machine())
    return dict(shape=shape, host=host_tag(), cpu=cpu,
                binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                go=subprocess.check_output(['go', 'version'], text=True).strip(),
                threads=os.environ['GOMAXPROCS'], heap_target=os.environ['GOMEMLIMIT'],
                gc=os.getenv('GOGC', '100'), order=list(MODES), limits=['1/500', '1/500'])


def bind(folder, metadata):
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / 'manifest.json'
    value = json.dumps(metadata, sort_keys=True, indent=2) + '\n'
    if file.exists():
        if file.read_text() != value:
            raise ValueError(f'{folder}: environment or binary changed, choose a new batch')
    else:
        if list(folder.glob('prove-*.json')):
            raise ValueError(f'{folder}: missing batch manifest')
        tmp = file.with_suffix('.tmp')
        tmp.write_text(value)
        tmp.replace(file)


def memory_capacity_mib():
    """Physical memory capped by the visible Linux cgroup limit, when present."""
    with open('/proc/meminfo') as info:
        total = next(int(line.split()[1]) // 1024 for line in info if line.startswith('MemTotal:'))
    for name in ('memory.max', 'memory/memory.limit_in_bytes'):
        limit = Path('/sys/fs/cgroup') / name
        if limit.is_file():
            value = limit.read_text().strip()
            if value.isdigit():
                total = min(total, int(value) // (1024 * 1024))
    return total


def run_batch(dst, shape, batch=None):
    """Caller holds exclusive(). Never join standalone arms from different runs."""
    for mode in MODES:
        load(shape, mode)
    binary = dst / f'w{shape[0]}r{shape[1]}'
    meta = manifest(binary, shape)
    if batch is None:
        # Same host, toolchain, binary, shape and runtime settings resume the same directory.
        key = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:20]
        batch = 'auto-%d-%d-%d-' % shape + key
    folder = R / 'repeats' / batch
    capacity = memory_capacity_mib()
    print(f'Visible memory limit: {capacity} MiB')
    if (shape == (256, 8, 16) and capacity < 13202
            and not path(shape, 'dense', 'prove', folder).exists()):
        raise SystemExit('Dense previously reached 13202 MiB live heap. Use a larger host.')
    with open('/proc/meminfo') as info:
        print(next(line.strip() for line in info if line.startswith('MemAvailable:')))
    bind(folder, meta)
    print('batch', folder, flush=True)
    run(dst, 'prove', [shape], folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', help='new ID, or existing ID to resume on the same host')
    parser.add_argument('shape', nargs='?', default='256,8,16', help='width,rank,clients')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}', args.batch):
        parser.error('invalid batch ID')
    shape = tuple(map(int, args.shape.split(',')))
    if shape not in GRID:
        parser.error('shape outside the P3.3.5 grid')
    width, rank, _ = shape
    os.environ.setdefault('GOMEMLIMIT', 'off')
    configure()
    with exclusive(), tempfile.TemporaryDirectory(prefix='p335-') as work:
        dst = Path(work)
        build(dst, [(width, rank)])
        run_batch(dst, shape, args.batch)
        report()


if __name__ == '__main__':
    main()
