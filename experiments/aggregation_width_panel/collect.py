"""Recheck measurements and summarize within-shape comparisons."""
import csv
from itertools import product
from pathlib import Path
from statistics import median
import sys

MODES = ("dense", "low-rank", "minimum")
SHAPES = tuple(product((64, 128, 256, 512), (4, 5, 8), (4, 8)))
CASES = ((64, 4, 8), (128, 4, 4), (256, 4, 4), (64, 8, 8))


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def shape(row):
    return tuple(int(row[k]) for k in ("width", "rank", "clients"))


def pct(a, b):
    return round(100*(1-a/b), 4)


def dense_minus_gram(width, rank, clients):
    # gnark v0.16.5 compresses a running sum at length 300 into one wire.
    # Each following compression therefore consumes 299 additional terms.
    k = (clients+1)*rank
    triangle = k*(k+1)//2
    dense = (k+1)*width**2 + (width**2-1)//299
    gram = triangle*(2*width+1+2*((width-1)//299)) + (triangle-1)//299
    return dense-gram


def constraints(grid):
    counts = {(shape(r), r["mode"]): int(r["constraints"]) for r in grid}
    if len(grid) != len(counts) or set(counts) != set(product(SHAPES, MODES)):
        raise ValueError("duplicate or missing compiled circuit")
    output = []
    for key in SHAPES:
        w, r, n = key
        dense, gram, joint = [counts[key, m] for m in MODES]
        if dense-gram != dense_minus_gram(*key) or joint <= gram:
            raise ValueError(f"unexpected circuit difference at {key}")
        output.append(dict(width=w, rank=r, clients=n, inner=(n+1)*r, dense=dense, gram=gram,
                           minimum=joint, gram_saved_pct=pct(gram, dense),
                           minimum_saved_pct=pct(joint, dense), added_for_minimum=joint-gram))
    return counts, output


def summarize(fixtures, trials, counts):
    if len(fixtures) != len(CASES) or {shape(r) for r in fixtures} != set(CASES):
        raise ValueError("unexpected proof fixtures")
    for r in fixtures:
        limit = (int(r["clients"])*2**32)**2//500**2
        if not 0 < int(r["upper"]) <= limit == int(r["threshold"]) < int(r["lower"]):
            raise ValueError("invalid certificate interval")
    if len(trials) != 9*len(CASES):
        raise ValueError("incomplete proof measurements")
    output = []
    for key, mode in product(CASES, MODES):
        group = [a for a in trials if shape(a) == key and a["mode"] == mode]
        if ([int(a["trial"]) for a in group] != [1, 2, 3] or
                sorted(int(a["position"]) for a in group) != [1, 2, 3]):
            raise ValueError("unbalanced trials")
        for a in group:
            if (a["verified"] != "1" or int(a["threshold_swap_rejected"]) != (a["trial"] == "1")
                    or int(a["constraints"]) != counts[key, mode] or int(a["proof_bytes"]) <= 0):
                raise ValueError("invalid proof measurements")
        metrics = {field: round(median(float(a[field]) for a in group), 3)
                   for field in ("prove_ms", "core_ms", "verify_ms", "peak_kib", "verify_peak_kib", "proof_bytes")}
        output.append(dict(width=key[0], rank=key[1], clients=key[2], mode=mode, samples=len(group),
                           constraints=counts[key, mode], **metrics))
    return output


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    counts, result = constraints(read(folder/"grid.csv"))
    save(folder/"constraints.csv", result)
    save(folder/"medians.csv", summarize(read(folder/"fixtures.csv"), read(folder/"trials.csv"), counts))
