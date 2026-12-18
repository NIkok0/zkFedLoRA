"""Replay one extended-budget miss using the same target, candidate and threshold."""
import csv
import json
import sys
from pathlib import Path

from .aggregation_error_bench import candidate_for, gram_squared
from .rank_lower_bound import prefix_bounds, verify_dominance
from .tinystories_aggregation_loop import CLIENTS, WEIGHTS, weight_sum, error_squared
from .tinystories_federated_bench import adapter_from_json, read_json
from .tinystories_minimum_policy import run


def replay(root, work):
    name = "joint-projection-paired-proof/chains/v_proj/round-1"
    src = root/name
    with (work/"extended.csv").open() as f:
        row, = [r for r in csv.DictReader(f) if r["source"] == name and r["output_rank"] == "7"
                and r["fraction_per_mille"] == "999"]
    threshold = int(row["extended_threshold"])
    receipt = src/"result.json"
    tool = work/"4-7-nine/tool"
    run(tool, "verify-decoder-round", root/"joint-value-keys/vk.bin", src/"plan.json", src/"submissions", receipt)
    raw = [read_json(src/f"submissions/client-{cid}/step-1/adapter.json") for cid in CLIENTS]
    clients = [adapter_from_json(c, rank=4) for c in raw]
    target = weight_sum(clients)
    output = candidate_for(target, WEIGHTS, 7)
    candidate = adapter_from_json(output, rank=7)
    upper = error_squared(target, candidate)
    if not upper == gram_squared(clients, candidate, WEIGHTS) <= threshold:
        raise ValueError("invalid candidate")
    cp, plan, witness = [work/f"ten-{s}.json" for s in ("candidate", "plan", "witness")]
    cp.write_text(json.dumps(output))
    witness.write_text(json.dumps(dict(clients=raw, candidate=output)))
    run(tool, "plan-aggregation-error", receipt, cp, *map(str, WEIGHTS), str(threshold), plan)
    for n, suffix in [(9, "nine"), (10, "ten")]:
        d = work/f"4-7-{suffix}"
        w = prefix_bounds(target.rows, 7, n, 25, balance=True)
        lower = verify_dominance([(c.b.rows, c.a.rows) for c in clients], 6, 0, w, client_rank=4)
        if (lower > threshold) != (n == 10):
            raise ValueError("unexpected boundary")
        q, proof = d/"extended.json", d/"extended.bin"
        q.write_text(json.dumps(w))
        elapsed = run(d/"tool", "prove-minimum-rank", d/"keys", plan, witness, q, proof,
                      reject="constraint" if n == 9 else None)
        if n == 9 and proof.exists():
            raise ValueError("unexpected proof")
        if n == 10:
            run(d/"tool", "verify-aggregation-error", d/"keys/vk.bin", receipt, plan, cp, proof)
        yield dict(source=name, output_rank=7, terms=n, upper=upper, threshold=threshold, lower=lower,
                   prove_or_reject_ms=elapsed, verified=int(n == 10), proof_bytes=proof.stat().st_size if n == 10 else 0)


if __name__ == "__main__":
    root, work = map(Path, sys.argv[1:])
    with (work/"ten.csv").open("x") as f:
        for row in replay(root, work):
            if not f.tell():
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
