"""Offline estimates for a single fixed batch, using locally measured medians."""
import argparse
import csv
import math


def decide(row, checks, bandwidth=None, cold_key=False, setup=False):
    if checks < 1 or (bandwidth is not None and (not math.isfinite(bandwidth) or bandwidth <= 0)):
        raise ValueError('positive checks and throughput required')
    saved_bytes = int(row['direct_B']) - int(row['recursive_B'])
    if cold_key:
        saved_bytes += int(row['direct_vk_B']) - int(row['recursive_vk_B'])
    gain = float(row['paired_saved_ms']) / 1000
    if bandwidth is not None:
        gain += saved_bytes / bandwidth
    extra = float(row['prove_s']) + (float(row['setup_s']) if setup else 0)
    margin = checks * gain - extra
    if not math.isfinite(margin):
        raise ValueError('invalid measurement')
    return ('recursive' if margin > 0 else 'direct'), margin


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv')
    parser.add_argument('--checks', type=int, required=True)
    parser.add_argument('--bytes-per-second', type=float)
    parser.add_argument('--cold-key', action='store_true')
    parser.add_argument('--include-setup', action='store_true')
    args = parser.parse_args()
    with open(args.csv, newline='') as f:
        print('n,choice,estimated_seconds_saved_by_recursion')
        for row in csv.DictReader(f):
            choice, margin = decide(row, args.checks, args.bytes_per_second, args.cold_key, args.include_setup)
            print(f"{row['n']},{choice},{margin:.6f}")
