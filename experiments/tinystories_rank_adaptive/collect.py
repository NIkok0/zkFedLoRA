"""Summarize independently replayable public measurements. No proof generation."""
import csv
from pathlib import Path
from statistics import mean, median
import sys


def collect(folder):
    def read(name):
        with (folder/name).open() as f:
            return list(csv.DictReader(f))
    rows = read("extended.csv")
    pairs = read("paired.csv")
    if len(rows) != 240 or len({(r["source"], r["output_rank"], r["fraction_per_mille"]) for r in rows}) != 240:
        raise ValueError("missing or duplicate offline cases")
    for r in rows:
        if not (int(r["lower"]) > int(r["threshold"]) and int(r["fixed9"]) > int(r["threshold"])
                and int(r["extended_reference"]) > int(r["extended_threshold"]) >= int(r["threshold"])
                and bool(int(r["extended_selected"])) == (int(r["fixed9"]) > int(r["extended_threshold"]))):
            raise ValueError("invalid offline comparison")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["metric", "setting", "value"])
    for key in ("selected", "extended_selected", "offline_fallback"):
        for n in sorted({int(r[key]) for r in rows}):
            out.writerow([key, n, sum(int(r[key]) == n for r in rows)])
    if len(pairs) != 12:
        raise ValueError("expected 12 measurements")
    for repeat in ("0", "1"):
        for f, n in [("900", 3), ("950", 6), ("999", 9)]:
            group = [r for r in pairs if r["repeat"] == repeat and r["fraction_per_mille"] == f]
            if (len(group) != 2 or {r["mode"]: int(r["terms"]) for r in group} != {"fixed": 9, "adaptive": n}
                    or len({(r["threshold"], r["upper"]) for r in group}) != 1):
                raise ValueError("unmatched proof pair")
            for r in group:
                if not (int(r["upper"]) <= int(r["threshold"]) < int(r["lower"])
                        and r["verified"] == "1" and int(r["proof_bytes"]) > 0):
                    raise ValueError("invalid proof measurement")
    for mode in ("fixed", "adaptive"):
        group = [r for r in pairs if r["mode"] == mode]
        for metric in ("select_ms", "prove_cli_ms", "verify_cli_ms"):
            out.writerow(["mean_"+metric, mode, round(mean(float(r[metric]) for r in group), 3)])
        out.writerow(["median_verify_cli_ms", mode, round(median(float(r["verify_cli_ms"]) for r in group), 3)])
        out.writerow(["mean_select_plus_prove_ms", mode,
                      round(mean(float(r["select_ms"])+float(r["prove_cli_ms"]) for r in group), 3)])


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
