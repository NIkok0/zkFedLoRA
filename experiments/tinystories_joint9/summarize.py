"""Match earlier padded/split and current split/joint replays by public statement."""
import csv
from pathlib import Path
from statistics import median


def read(path, tools):
    with path.open() as f:
        pairs = {}
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in ("round", "client", "step", "statement_sha256"))
            pair = pairs.setdefault(key, {})
            if row["verified"] != "1" or row["tool"] in pair:
                raise ValueError(f"invalid or duplicate result for {key}")
            pair[row["tool"]] = row
    if len(pairs) != 8 or any(set(pair) != set(tools) for pair in pairs.values()):
        raise ValueError("expected eight complete pairs")
    return pairs


def summarize(previous, current):
    old = read(previous, ["pad9", "split9"])
    new = read(current, ["split9", "joint9"])
    if old.keys() != new.keys():
        raise ValueError("statement mismatch")
    sizes = {}
    for key in new:
        for row in [*old[key].values(), *new[key].values()]:
            parts = tuple(int(row[k]) for k in ("header_bytes", "matrix_bytes", "arithmetic_bytes"))
            if sum(parts) != int(row["proof_bytes"]) or sizes.setdefault(row["tool"], parts) != parts:
                raise ValueError("inconsistent component sizes")
    print("header, matrix, arithmetic, total")
    for name, parts in sizes.items():
        print(name, *parts, sum(parts))
    for metric in ("wall_s", "cpu_s", "verify_cli_s"):
        baseline, joint = [[float(pair[name][metric]) for pair in new.values()]
                           for name in ("split9", "joint9")]
        ratios = [b/a for a, b in zip(baseline, joint)]
        print(metric, "medians", median(baseline), median(joint),
              "paired median ratio", median(ratios), "joint faster", sum(x < 1 for x in ratios))


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    summarize(here.parent / "tinystories_split9/paired.csv", here / "paired.csv")
