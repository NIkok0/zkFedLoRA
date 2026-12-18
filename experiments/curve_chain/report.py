"""Dispatch audits and project their original JSON onto common benchmark columns."""
import csv
from importlib import import_module
import json
from pathlib import Path
from statistics import median
import sys

from profiles import PROFILES


def arms(profile, result):
    data = result.get('proof', result)
    if profile == 'hetero':
        _, size, fft = data['outer_shape']
        cases = list(data['cases'].values())
        yield 'padded', dict(constraints=size, fft=fft, outer_setup_s=data['outer_setup_s'],
                             median_outer_s=median(t for c in cases for t in c['outer_s']),
                             median_serial_s=median(c['serial_s'] for c in cases),
                             verify_ms=median(c['verify_ms'] for c in cases))
    elif profile == 'recursion':
        for group in ('shapes', 'reuse'):
            for n, values in data[group].items():
                yield f'{group}-{n}', values
    elif profile == 'msm':
        for name in ('baseline', 'combined', 'eight'):
            size, fft = (data['combined_sweep'][8] if name == 'eight'
                         else data['five_slot_ablation'][name])
            yield name, dict(data[name], constraints=size, fft=fft)
    elif profile == 'generalize':
        for name in ('8', '9'):
            yield name, data['boundary'][name]
    elif 'scheme' in data:
        yield 'shared', data['scheme']
    else:
        yield from data['schemes'].items()


def metrics(reports, stream=None):
    writer = csv.writer(stream or sys.stdout, lineterminator='\n')
    writer.writerow(['profile', 'arm', 'outer_constraints', 'fft', 'outer_setup_s',
                     'median_outer_s', 'median_serial_s', 'median_verify_ms'])
    for profile, data in reports:
        for arm, row in arms(profile, data):
            writer.writerow([profile, arm, row.get('outer_constraints', row.get('constraints')),
                             row['fft'], row.get('outer_setup_s'),
                             row.get('median_outer_s', row.get('outer_median_s')),
                             row.get('median_serial_s'), row.get('median_verify_ms', row.get('verify_ms'))])


def print_summary(summarize):
    # Legacy direct invocation of the individual audit modules.
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, allow_nan=False))


def read(profile, folder):
    root = Path(folder)
    if profile == 'open' and (root / 'trial').is_dir():
        root = root / 'trial'
    return import_module(profile + '_summary').summary(root)


if __name__ == '__main__':
    action, *args = sys.argv[1:]
    names = args[::2]
    if (not names or len(args) % 2 or any(n not in PROFILES for n in names)
            or len(set(names)) != len(names) or (action == 'summary' and len(names) != 1)):
        sys.exit(2)
    # Finish all audits before emitting a table. Never trust a saved summary.json.
    reports = [(n, read(n, d)) for n, d in zip(names, args[1::2], strict=True)]
    if action == 'metrics':
        metrics(reports)
    elif action == 'summary':
        print(json.dumps(reports[0][1], indent=2, allow_nan=False))
    else:
        sys.exit(2)
