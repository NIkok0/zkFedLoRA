"""Replay previous budgets exactly, with a capped nine-term fallback."""
import csv
import sys
from pathlib import Path

from .rank_lower_bound import select_certificate
from .tinystories_rank_coverage import archives, offline_reference
from .tinystories_aggregation_loop import weight_sum
from .tinystories_federated_bench import adapter_from_json, read_json


def sweep(root, baseline):
    with baseline.open() as f:
        rows = list(csv.DictReader(f))
    sources = {str(d.relative_to(root)): (r, p) for r, d, p in archives(root)}
    for source, (r, path) in sources.items():
        clients = [adapter_from_json(c, rank=r) for c in read_json(path)["clients"]]
        factors = [(c.b.rows, c.a.rows) for c in clients]
        target = weight_sum(clients)
        references = {}
        for a in rows:
            if a["source"] != source:
                continue
            k, t = int(a["output_rank"]), int(a["threshold"])
            if not int(a["upper"]) <= t < int(a["reference"]):
                raise ValueError("invalid reference interval")
            w = select_certificate(target.rows, factors, k, t, r)
            fixed = select_certificate(target.rows, factors, k, t, r, (9,))
            if fixed:
                b = fixed["bounds"]
                if any(sum(b[:n]) != int(a[f"balanced_t{n}"]) for n in (3, 6)):
                    raise ValueError("baseline changed")
                if not w or w["bounds"] != b[:len(w["bounds"])]:
                    raise ValueError("prefix mismatch")
            # Challenge the matching nine-term reference with the full client-rank cap.
            if k not in references:
                references[k] = max(int(a["reference"]), offline_reference(target, k, 4*r-k+1))
            u = int(a["upper"])
            harder = u + (references[k]-u)*int(a["fraction_per_mille"])//1000
            alt = select_certificate(target.rows, factors, k, harder, r)
            # Offline sweep. One ten-term case is also replayed separately.
            fallback = None if alt else select_certificate(target.rows, factors, k, harder, r, (10, 11, 12))
            yield dict(source=source, output_rank=k, fraction_per_mille=a["fraction_per_mille"],
                       threshold=t, selected=len(w["bounds"]) if w else 0,
                       lower=sum(w["bounds"]) if w else 0, fixed9=sum(fixed["bounds"]) if fixed else 0,
                       extended_reference=references[k], extended_threshold=harder,
                       extended_selected=len(alt["bounds"]) if alt else 0,
                       offline_fallback=len(fallback["bounds"]) if fallback else 0)


if __name__ == "__main__":
    root, baseline, output = map(Path, sys.argv[1:])
    with output.open("x") as f:
        for row in sweep(root, baseline):
            if not f.tell():
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
