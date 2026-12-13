"""Check proof receipts and count strict offline lower-bound passes, paired by budget."""
import csv
import sys
from pathlib import Path


def collect(folder):
    def rows(name):
        with (folder / name).open() as f:
            return list(csv.DictReader(f))

    proofs = rows("proofs.csv")
    if [(p["input_rank"], p["output_rank"]) for p in proofs] != [("4", "7"), ("8", "6")]:
        raise ValueError("unexpected rank pairs")
    for p in proofs:
        if not (int(p["upper_sse"]) <= int(p["threshold"]) < int(p["lower_sse"])
                and int(p["proof_bytes"]) > 0 and all(p[k] == "1" for k in
                ("verified", "threshold_swap_rejected", "zero_direction_rejected"))):
            raise ValueError("invalid proof measurements")

    data = rows("coverage.csv")
    fractions = [0, 500, 900, 990, 999]
    cases = set()
    for r in data:
        u, t, ref, f = (int(r[k]) for k in ("upper", "threshold", "reference", "fraction_per_mille"))
        if not u <= t < ref or t != u + (ref-u)*f//1000:
            raise ValueError("invalid budget")
        cases.add((r["source"], r["output_rank"], f))
    pairs = {(s, k) for s, k, _ in cases}
    if (len(data) != 240 or len(pairs) != 48 or len({s for s, _ in pairs}) != 8
            or cases != {(s, k, f) for s, k in pairs for f in fractions}):
        raise ValueError("incomplete sweep")

    anchor, = [r for r in data if r["source"] == "rank-lift-audit-4"
               and r["output_rank"] == "7" and r["fraction_per_mille"] == "900"]
    boundary = rows("boundary.csv")
    if [(r["terms"], r["balanced"]) for r in boundary] != [("3", "0"), ("6", "0"), ("3", "1")]:
        raise ValueError("missing witness variants")
    for r, key, expected in zip(boundary, ("b25_t3", "b25_t6", "balanced_t3"), (0, 1, 1)):
        if (any(r[k] != anchor[k] for k in ("upper", "threshold", "reference"))
                or r["lower"] != anchor[key] or (int(r["lower"]) > int(r["threshold"])) != expected
                or int(r["verified"]) != expected or (int(r["proof_bytes"]) > 0) != expected):
            raise ValueError("boundary replay disagrees with sweep")

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["fraction_per_mille", "terms", "cases", "b25", "balanced", "rescued", "lost", "either"])
    for f in fractions + ["all"]:
        group = [r for r in data if f == "all" or int(r["fraction_per_mille"]) == f]
        for n in (1, 3, 6):
            fixed, balanced = [{i for i, r in enumerate(group) if int(r[f"{mode}_t{n}"]) > int(r["threshold"])}
                               for mode in ("b25", "balanced")]
            writer.writerow([f, n, len(group), len(fixed), len(balanced), len(balanced-fixed),
                             len(fixed-balanced), len(fixed | balanced)])


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
