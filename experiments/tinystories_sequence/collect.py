"""Validate every trial against the independent wire calculation and summarize."""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from cost import LENGTHS, RANKS, best, ceil_power, cost, label


def extract(log):
    text = log.read_text()
    if "--- PASS: TestSequenceLayoutSweep" not in text or "FAIL" in text:
        raise ValueError("incomplete or failed sweep")
    choices = {}
    samples = defaultdict(dict)
    for line in text.splitlines():
        if "CHOICE " in line:
            n, rank, layout = line.split("CHOICE ")[1].split(",")
            key = int(n), int(rank)
            if key in choices:
                raise ValueError("duplicate choice")
            choices[key] = tuple(map(int, layout.strip("[]").split()))
        if "BENCH " in line:
            fields = re.fullmatch(r".*BENCH (\d+),(\d+),(\d+),\[([\d ]+)\],(\d+),(\d+),(\d+),(\d+),(\d+)", line)
            n, r, trial = map(int, fields.groups()[:3])
            blocks = tuple(map(int, fields[4].split()))
            m, h, total, prove, verify = map(int, fields.groups()[4:])
            runs = samples[n, r, blocks]
            if (m, h, total) != cost(n, blocks) or trial in runs or min(prove, verify) <= 0:
                raise ValueError(line)
            runs[trial] = prove, verify
    expected = {(n, r): best(n, r) for n in LENGTHS for r in RANKS}
    if choices != expected:
        raise ValueError("layout mismatch between Go and independent enumeration")
    required = {(n, r, b) for (n, r), layout in choices.items() for b in {(ceil_power(r),), layout}}
    if set(samples) != required or any(set(v) != {1, 2, 3} for v in samples.values()):
        raise ValueError("missing trial or unexpected layout")
    return samples


def write(log, out):
    samples = extract(log)
    with (out / "trials.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["tokens", "rank", "blocks", "trial", "matrix_bytes", "header_estimate",
                         "bundle_estimate", "matrix_prove_us", "matrix_verify_us", "dense_equal", "verified"])
        for (n, r, b), runs in samples.items():
            for trial, times in runs.items():
                writer.writerow([n, r, label(b), trial, *cost(n, b), *times, 1, 1])

    with (out / "summary.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["tokens", "rank", "padded", "selected", "padded_bundle_estimate",
                         "selected_bundle_estimate", "saved_pct", "padded_matrix_prove_ms",
                         "selected_matrix_prove_ms", "padded_matrix_verify_ms", "selected_matrix_verify_ms",
                         "matrix_prove_ratio", "matrix_verify_ratio", "bounded_blocks", "bounded_bundle_estimate"])
        for n in LENGTHS:
            for r in RANKS:
                pad, selected = (ceil_power(r),), best(n, r)
                before, after = cost(n, pad)[2], cost(n, selected)[2]
                bounded = best(n, r, bounded=True)
                if (n, r, bounded) not in samples:
                    raise ValueError("bounded policy needs another measurement")
                p, q, v, w = [median(pair[i] for pair in samples[n, r, b].values()) / 1000
                              for i in (0, 1) for b in (pad, selected)]
                writer.writerow([n, r, label(pad), label(selected), before, after,
                                 round(100 * (1-after/before), 3), p, q, v, w, round(q/p, 4), round(w/v, 4),
                                 label(bounded), cost(n, bounded)[2]])


if __name__ == "__main__":
    write(Path(sys.argv[1]), Path(sys.argv[2]))
