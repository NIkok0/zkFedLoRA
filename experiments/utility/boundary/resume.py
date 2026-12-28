"""Resume the P3.3.5 sweep, prioritizing width 128 and then smaller circuits."""
import argparse
from pathlib import Path

from report import CROSS_HOST, comparable, evidence, report
from server import run_batch
from run import GRID, MODES, configure, exclusive, load, paired, run


def sweep(dst, limit):
    configure()
    run(dst, 'scan', GRID)
    for clients in (10, 11):
        paired(dst, (64, 8, clients))
    report()
    seen = comparable(evidence())
    priority = {(128, 8, 8): 0, (128, 8, 16): 1}

    def scheduling_key(shape):
        dense, shared = [load(shape, mode)['constraints'] for mode in MODES]
        total = dense + shared
        gap = abs(dense - shared) / max(dense, shared)
        if total > limit:
            return priority.get(shape, 2), 1, total, gap
        return priority.get(shape, 2), 0, gap, total

    for shape in sorted(set(GRID) - seen, key=scheduling_key):
        if shape not in CROSS_HOST and sum(load(shape, m)['constraints'] for m in MODES) <= limit:
            paired(dst, shape)
        else:
            run_batch(dst, shape)
        report()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dst', type=Path)
    parser.add_argument('limit', type=int, nargs='?', default=3200000)
    args = parser.parse_args()
    with exclusive():
        sweep(args.dst.resolve(), args.limit)
