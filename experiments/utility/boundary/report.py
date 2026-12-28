"""Recompute P3.3.5 from validated trials. Keep execution batches independent."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

from run import GRID, MODES, R, exclusive, load, path, validate_paired, validate_trial

HISTORY = ('joint_scale.csv', 'holdout_raw.csv', 'cost_raw.csv',
           'relative_raw.csv', 'disagreement_raw.csv', 'transfer/trials.csv')
# These arms were completed across environment restarts. Preserve the medians.
CROSS_HOST = {(128, 8, 16), (256, 8, 16)}


def save(name, rows):
    if not rows:
        raise ValueError(f'No rows for {name}')
    with NamedTemporaryFile('w', dir=R, delete=False) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    Path(handle.name).replace(R / name)


def add(data, shape, source, trial, mode, record):
    validate_trial(record)
    group = data[shape, source]
    if (mode, trial) in group:
        raise ValueError(f'Duplicate trial in {source}: {shape}, {mode}, {trial}')
    group[mode, trial] = record


def history(data):
    for name in HISTORY:
        file = R.parent / name
        with file.open() as handle:
            for row in csv.DictReader(handle):
                width, mode = int(row['width']), row['mode']
                if mode not in MODES:
                    continue
                if file.name == 'trials.csv':
                    if row['model'] != f'b{width}':
                        continue
                    shape = width, 2, 2
                    trial = row['seed'], row['round'], row['layer']
                    row['prove_ms'] = row['gen_ms']
                else:
                    shape = width, int(row['rank']), int(row['clients'])
                    trial = int(row['trial'])
                    if trial == 0 or shape[1] not in (2, 4, 8):
                        continue
                add(data, shape, file.name, trial, mode, row)


def separate(data, folder, source, expected=None):
    groups = defaultdict(dict)
    for file in sorted(folder.glob('prove-*.json')):
        _, width, rank, clients, mode = file.stem.split('-')
        shape = int(width), int(rank), int(clients)
        if mode not in MODES or (expected is not None and expected != shape):
            raise ValueError(f'{file}: unexpected shape or mode')
        groups[shape][mode] = load(shape, mode, 'prove', folder)
    for shape, arms in groups.items():
        if len(arms) < 2:
            continue
        for mode, arm in arms.items():
            for trial in arm['trials'][1:]:
                add(data, shape, source, trial['trial'], mode, {**arm, **trial})


def summarize(shape, source, items):
    trials = {trial for _, trial in items}
    if len(items) != 2 * len(trials) or len(trials) < 4:
        raise ValueError(f'{source}: incomplete pairs for {shape}')
    row = dict(width=shape[0], rank=shape[1], clients=shape[2], grid=int(shape in GRID),
               source=source, pairs=len(trials))
    for mode in MODES:
        arm = [items[mode, j] for j in trials]
        if path(shape, mode).exists():
            scan = load(shape, mode)
            if any(int(x[k]) != scan[k] for x in arm for k in ('constraints', 'domain')):
                raise ValueError(f'{source}: circuit differs from scan for {shape}, {mode}')
        for metric in ('prove_ms', 'verify_ms'):
            row[f'{mode}_{metric}'] = median(float(x[metric]) for x in arm)
    if source == 'separate' and shape in CROSS_HOST:
        row.update(shared_wins='', ratio='', winner='', band='cross_host')
    else:
        ratio = row['shared_prove_ms'] / row['dense_prove_ms']
        wins = sum(float(items['shared', j]['prove_ms']) < float(items['dense', j]['prove_ms'])
                   for j in trials)
        row.update(shared_wins=wins, ratio=ratio,
                   winner='shared' if ratio < 1 else 'dense' if ratio > 1 else 'tie',
                   band='shared' if ratio < .95 else 'dense' if ratio > 1.05 else 'close')
    return row


def evidence():
    data = defaultdict(dict)
    history(data)
    for file in sorted(R.glob('paired-*.csv')):
        shape = tuple(map(int, file.stem.split('-')[1:]))
        for row in validate_paired(file):
            trial = int(row['trial'])
            if trial:
                add(data, shape, file.name, trial, row['mode'], row)
    separate(data, R, 'separate')
    for folder in sorted((R / 'repeats').glob('*')):
        if folder.is_dir():
            if not (folder / 'manifest.json').exists() and not list(folder.glob('prove-*.json')):
                continue
            meta = json.loads((folder / 'manifest.json').read_text())
            shape = tuple(meta['shape'])
            if (shape not in GRID or not meta['host'] or not meta['binary_sha256']
                    or meta['limits'] != ['1/500', '1/500'] or meta['order'] != list(MODES)):
                raise ValueError(f'{folder}: invalid manifest')
            separate(data, folder, f'repeats/{folder.name}', shape)
    return [summarize(shape, source, items)
            for (shape, source), items in sorted(data.items())]


def comparable(measured):
    """Count a grid shape once, even if repeated or previously split across hosts."""
    return {(r['width'], r['rank'], r['clients']) for r in measured
            if r['grid'] and r['band'] != 'cross_host' and r['ratio'] != ''}


def report():
    measured = evidence()
    grid = []
    for shape in GRID:
        sources = [x['source'] for x in measured
                   if (x['width'], x['rank'], x['clients']) == shape]
        row = dict(width=shape[0], rank=shape[1], clients=shape[2],
                   timing=';'.join(sources) or 'pending')
        for mode in MODES:
            scan = load(shape, mode) if path(shape, mode).exists() else {}
            for key in ('constraints', 'domain'):
                row[f'{mode}_{key}'] = scan.get(key, '')
        for key in ('constraints', 'domain'):
            dense, shared = [row[f'{mode}_{key}'] for mode in MODES]
            choice = 'pending'
            if dense and shared:
                choice = 'tie' if dense == shared else 'dense' if dense < shared else 'shared'
            row[f'{key}_choice'] = choice
        grid.append(row)
    save('measured.csv', measured)
    save('grid.csv', grid)
    print('timing batches', len(measured), 'grid measured', sum(x['timing'] != 'pending' for x in grid),
          'grid comparable', len(comparable(measured)), 'solved pairs', sum(x['constraints_choice'] != 'pending' for x in grid))


if __name__ == '__main__':
    with exclusive():
        report()
