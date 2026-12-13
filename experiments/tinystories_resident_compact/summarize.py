"""Reconcile measured round traffic with the archived round-two v_proj payloads."""
import csv
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (HERE / name).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def check(ok):
    if not ok:
        raise ValueError("unexpected paired round records")


def summarize(steps, rounds):
    check(len(steps) == 16 and len(rounds) == 2)
    reference = read(HERE.parent / "tinystories_protocol_cost/payloads.csv")
    result = []
    for rank, mode in (("5", "dynamic"), ("8", "fixed8")):
        old, = [r for r in reference if (r["mode"], r["layer"], r["round"]) == (mode, "v_proj", "2")]
        round_row, = [r for r in rounds if r["rank"] == rank]
        group = [r for r in steps if r["rank"] == rank]
        check([(int(r["client"]), int(r["step"])) for r in group] ==
              [(c, s) for c in (7, 9, 11, 13) for s in (0, 1)])
        check(round_row["accepted"] == "4" and round_row["rejected"] == "0")
        check(round_row["old_receipt_bytes"] == round_row["new_receipt_bytes"] == old["receipt"])
        check(all(r["new_bytes"] == "7452" and r["old_bytes"] == "35868" for r in group))
        old_bytes = sum(int(r["old_bytes"]) for r in group)
        new_bytes = sum(int(r["new_bytes"]) for r in group)
        check(old_bytes == int(old["bundles"]))
        before = int(old["upload"])
        metadata = sum(int(r["adapter_bytes"])+int(r["statement_bytes"]) for r in group)
        check(old_bytes + metadata == before)
        after = new_bytes + metadata
        result.append(dict(rank=rank, policy=mode, old_bundles=old_bytes, compact_bundles=new_bytes,
                           old_upload=before, compact_upload=after,
                           upload_saved_pct=round(100*(1-after/before), 3),
                           median_prove_ms=round(median(float(r["prove_ms"]) for r in group), 3),
                           median_verify_cli_ms=round(median(float(r["verify_cli_ms"]) for r in group), 3)))
    return result


if __name__ == "__main__":
    if len(sys.argv) == 2:
        for name in ("steps", "round"):
            save(name+".csv", [row for rank in (5, 8)
                               for row in read(Path(sys.argv[1])/f"run{rank}"/(name+".csv"))])
    save("summary.csv", summarize(read(HERE/"steps.csv"), read(HERE/"round.csv")))
