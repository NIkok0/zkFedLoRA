"""Rebuild public tables. Only the response section is a new measured wire."""
import csv
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (HERE / name).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(records):
    if len(records) != 18:
        raise ValueError("expected 18 paired trials")
    rows = []
    for ref in read(HERE.parent / "tinystories_fold/summary.csv"):
        rank = int(ref["rank"])
        group = [r for r in records if r["rank"] == rank]
        if [r["trial"] for r in group] != list(range(1, 7)):
            raise ValueError("unpaired data")
        row = dict(rank=rank)
        for key in ("matrix", "old_response", "compact_response", "old_constraints",
                    "compact_constraints", "old_public", "compact_public"):
            values = {r[key] for r in group}
            if len(values) != 1:
                raise ValueError(key)
            row[key] = values.pop()
        if (row["matrix"] != int(ref["fold_bytes"]) or row["old_response"] != 513*32
                or row["compact_response"] != 32+772 or row["old_public"]-row["compact_public"] != 502):
            raise ValueError("wrong shape")
        for key in ("old_verify_us", "extra_prove_us", "compact_verify_us"):
            if any(r[key] <= 0 for r in group):
                raise ValueError(key)
            row[key] = median(r[key] for r in group)
        row["projected_bundle"] = 16844-row["old_response"]+row["compact_response"]+row["matrix"]+164
        rows.append(row)
    return rows


def projection(rows):
    sizes = {r["rank"]: r["projected_bundle"] for r in rows}
    result = []
    for ref in read(HERE.parent / "tinystories_fold/projection.csv"):
        mode = ref["policy"]
        original = int(ref["archived"])
        total = 0
        for record in read(HERE.parent / "tinystories_protocol_cost/payloads.csv"):
            if record["mode"] == mode:
                total += int(record["transcript"]) - int(record["bundles"]) + 8*sizes[int(record["r"])]
        fold = int(ref["fold"])
        if fold-total != 128*(16416-804):
            raise ValueError("projection mismatch")
        result.append(dict(mode=mode, archived=original, projected_fold=fold, projected_compact=total,
                           pct_vs_archived=round(100*(1-total/original), 3),
                           pct_vs_fold=round(100*(1-total/fold), 3)))
    return result


if __name__ == "__main__":
    rows = summarize([{k: int(v) for k, v in r.items()} for r in read(HERE / "trials.csv")])
    save("summary.csv", rows)
    save("projection.csv", projection(rows))
