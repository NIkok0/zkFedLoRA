"""Cost-based admission for measured proof topologies. No shape extrapolation."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

RECORDS = Path(__file__).resolve().parents[1]/'parallel_tree/records'
MODES = ('flat', 'tree1', 'tree2', 'tree4')
SHAPE = (16, 64, 4, 5, 8)  # clients, width, initial rank, intermediate rank, CPU budget


def traces(path=RECORDS):
    result = {}
    for mode in MODES:
        with (path/(mode+'.csv')).open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 8 or any(r['mode'] != mode or int(r['round']) != i
                                 for i,r in enumerate(rows,1)):
            raise ValueError('incomplete or mismatched trace')
        result[mode] = rows
    return result


def fit(rows, count=8, margin=10):
    if not 1 <= count <= 8 or type(margin) != int or margin < 0:
        raise ValueError('invalid calibration window or margin')
    profile = {}
    for mode in MODES:
        sample = rows[mode][:count]
        wall = [float(r['wall_s']) for r in sample]
        peak = [int(r['peak_kib']) for r in sample]
        startup = float(sample[0]['startup_s'])
        if len(sample)!=count or not all(math.isfinite(v) and v>0 for v in wall+peak+[startup]):
            raise ValueError('invalid measurements')
        profile[mode] = dict(startup=startup, latency=mean(wall),
                             reserve_kib=(max(peak)*(100+margin)+99)//100)
    return profile


def choose(profile, memory_mib, rounds, *, warm=False, groups=False, shape=SHAPE):
    if shape != SHAPE:
        raise ValueError('uncalibrated workload or CPU budget')
    if any(type(x)!=int or x<=0 for x in (memory_mib, rounds)):
        raise ValueError('positive integer MiB and rounds required')
    options = []
    for mode in MODES:
        if groups and mode == 'flat':
            continue
        p = profile[mode]
        if p['reserve_kib'] > memory_mib*1024:
            continue
        seconds = (0 if warm else p['startup']) + rounds*p['latency']
        options.append(dict(mode=mode, seconds=round(seconds,6),
                            reserve_kib=p['reserve_kib'], kernel='dense' if mode=='flat' else 'gram',
                            budget=None if mode=='flat' else 'adaptive-64'))
    options.sort(key=lambda o:(o['seconds'],o['reserve_kib'],o['mode']))
    return dict(selected=options[0]['mode'] if options else None, feasible=options)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--memory-mib', type=int, required=True)
    parser.add_argument('--rounds', type=int, required=True)
    parser.add_argument('--warm', action='store_true')
    parser.add_argument('--groups', action='store_true', help='require intermediate group certificates')
    parser.add_argument('--margin', type=int, default=10)
    for key, default in zip(('clients','width','rank','mid-rank','cpus'), SHAPE):
        parser.add_argument('--'+key, type=int, default=default)
    a = parser.parse_args()
    try:
        result = choose(fit(traces(), margin=a.margin), a.memory_mib, a.rounds,
                        warm=a.warm, groups=a.groups,
                        shape=(a.clients,a.width,a.rank,a.mid_rank,a.cpus))
    except ValueError as e:
        parser.error(str(e))
    print(json.dumps(result, indent=2))
    if not result['selected']:
        raise SystemExit(2)
