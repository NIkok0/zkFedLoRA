"""Replay one known-minimum case with a three- and a six-term certificate."""
import csv
import json
import sys
from pathlib import Path

from .rank_lower_bound import prefix_bounds
from .tinystories_aggregation_loop import weight_sum
from .tinystories_federated_bench import adapter_from_json, read_json
from .tinystories_minimum_policy import run


def replay(root, work):
    src = work/"4-7"
    receipt = root/"rank-lift-audit-4/result.json"
    target = weight_sum([adapter_from_json(c, rank=4) for c in read_json(src/"witness.json")["clients"]])
    with (work/"coverage.csv").open() as f:
        row, = [r for r in csv.DictReader(f) if r["source"] == "rank-lift-audit-4"
                and r["output_rank"] == "7" and r["fraction_per_mille"] == "900"]
    t = int(row["threshold"])
    if not int(row["upper"]) <= t < int(row["reference"]) or not int(row["b25_t3"]) <= t < int(row["b25_t6"]):
        raise ValueError("unexpected reference interval")
    plan = work/"boundary-plan.json"
    plan.write_text(json.dumps(dict(read_json(src/"plan.json"), max_squared_residual=str(t))))
    for terms, balance in [(3, False), (6, False), (3, True)]:
        d = src if terms == 3 else work/"4-7-six"
        witness = prefix_bounds(target.rows, 7, terms, 25, balance=balance)
        label = "balanced" if balance else "boundary"
        accepted = terms == 6 or balance
        q, proof = d/f"{label}-lower.json", d/f"{label}-proof.bin"
        q.write_text(json.dumps(witness))
        cmd = [d/"tool", "prove-minimum-rank", d/"keys", plan, src/"witness.json", q, proof]
        elapsed = run(*cmd, reject=None if accepted else "constraint")
        if not accepted and proof.exists():
            raise ValueError("unexpected short certificate")
        if accepted:
            run(d/"tool", "verify-aggregation-error", d/"keys/vk.bin", receipt, plan, src/"candidate.json", proof)
        yield dict(input_rank=4, output_rank=7, terms=terms, balanced=int(balance), upper=row["upper"], threshold=t,
                   lower=sum(witness["bounds"]), reference=row["reference"], prove_or_reject_ms=elapsed,
                   verified=int(accepted), proof_bytes=proof.stat().st_size if proof.exists() else 0)


if __name__ == "__main__":
    root, work = map(Path, sys.argv[1:])
    with (work/"boundary.csv").open("x") as f:
        for row in replay(root, work):
            if not f.tell():
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
