"""Paired CLI replay on three budgets of the same rank-7 candidate."""
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

from .rank_lower_bound import select_certificate
from .tinystories_aggregation_loop import weight_sum, error_squared
from .tinystories_federated_bench import adapter_from_json, read_json
from .tinystories_minimum_policy import run


def replay(root, frontier, work):
    src = frontier/"4-7"
    keys = {3: src, 6: frontier/"4-7-six", 9: work/"4-7-nine"}
    archive = root/"rank-lift-audit-4"
    receipt = archive/"result.json"
    run(src/"tool", "verify-decoder-round", root/"joint-value-keys/vk.bin",
        archive/"plan.json", archive/"submissions", receipt)
    clients = [adapter_from_json(c, rank=4) for c in read_json(src/"witness.json")["clients"]]
    target = weight_sum(clients)
    factors = [(c.b.rows, c.a.rows) for c in clients]
    upper = error_squared(target, adapter_from_json(read_json(src/"candidate.json"), rank=7))
    with (frontier/"coverage.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if r["source"] == "rank-lift-audit-4" and r["output_rank"] == "7")
    if upper != int(row["upper"]):
        raise ValueError("different candidate")
    for repeat in range(2):
        for fraction in (900, 950, 999):
            t = upper + (int(row["reference"])-upper)*fraction//1000
            plan = work/f"plan-{repeat}-{fraction}.json"
            plan.write_text(json.dumps(dict(read_json(src/"plan.json"), max_squared_residual=str(t))))
            for mode in (["adaptive", "fixed"] if not repeat else ["fixed", "adaptive"]):
                start = perf_counter()
                w = select_certificate(target.rows, factors, 7, t, 4, (9,) if mode == "fixed" else (3, 6, 9))
                elapsed = round(1000*(perf_counter()-start), 3)
                if w is None:
                    raise ValueError("no certificate")
                n = len(w["bounds"])
                d = keys[n]
                q = work/f"{repeat}-{fraction}-{mode}.json"
                proof = q.with_suffix(".bin")
                q.write_text(json.dumps(w))
                ms = run(d/"tool", "prove-minimum-rank", d/"keys", plan, src/"witness.json", q, proof)
                verify = run(d/"tool", "verify-aggregation-error", d/"keys/vk.bin", receipt,
                             plan, src/"candidate.json", proof)
                yield dict(repeat=repeat, fraction_per_mille=fraction, mode=mode, terms=n,
                           upper=upper, threshold=t, lower=sum(w["bounds"]), select_ms=elapsed,
                           prove_cli_ms=ms, verify_cli_ms=verify, proof_bytes=proof.stat().st_size, verified=1)


if __name__ == "__main__":
    root, frontier, work = map(Path, sys.argv[1:])
    with (work/"paired.csv").open("x") as f:
        for row in replay(root, frontier, work):
            if not f.tell():
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
