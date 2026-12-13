"""Single-round Q16 minimum-rank certificates with fixed, retrospective budgets."""
import csv
import hashlib
import json
from pathlib import Path
import sys

from .aggregation_error_bench import candidate_for, gram_squared
from .rank_lower_bound import prefix_bounds, verify_dominance
from .tinystories_aggregation_loop import CLIENTS, DENOMINATOR, WEIGHTS, error_squared, weight_sum
from .tinystories_federated_bench import adapter_from_json, read_json
from .tinystories_minimum_policy import run


def prove(root, work, r, k, units):
    src = root/f"rank-lift-audit-{r}"
    d = work/f"{r}-{k}"
    tool, keys = d/"tool", d/"keys"
    receipt = src/"result.json"
    local = root/("joint-value-keys" if r == 4 else "joint-value-rank8-keys")
    run(tool, "verify-decoder-round", local/"vk.bin", src/"plan.json", src/"submissions", receipt)
    raw = [read_json(src/f"submissions/client-{cid}/step-1/adapter.json") for cid in CLIENTS]
    if raw != read_json(src/"fixed-witness.json")["clients"]:
        raise ValueError("different client submissions")
    clients = [adapter_from_json(c, rank=r) for c in raw]
    factors = [(c.b.rows, c.a.rows) for c in clients]
    target = weight_sum(clients)
    output = candidate_for(target, WEIGHTS, k)
    candidate = adapter_from_json(output, rank=k)
    upper = error_squared(target, candidate)
    threshold = (units*DENOMINATOR)**2 // 10**10
    lower = prefix_bounds(target.rows, k, 3, 25)
    bound = verify_dominance(factors, k-1, threshold, lower, client_rank=r)
    if not upper == gram_squared(clients, candidate, WEIGHTS) <= threshold < bound:
        raise ValueError("invalid certificate")
    plan, cp, witness, q, proof = [d/name for name in ("plan.json", "candidate.json", "witness.json",
                                                       "lower.json", "proof.bin")]
    cp.write_text(json.dumps(output))
    witness.write_text(json.dumps(dict(clients=raw, candidate=output)))
    q.write_text(json.dumps(lower))
    run(tool, "plan-aggregation-error", receipt, cp, *map(str, WEIGHTS), str(threshold), plan)
    vk = keys/"vk.bin"
    ms = run(tool, "prove-minimum-rank", keys, plan, witness, q, proof)
    verify = run(tool, "verify-aggregation-error", vk, receipt, plan, cp, proof)
    changed = d/"other.json"
    changed.write_text(json.dumps(dict(read_json(plan), max_squared_residual=str(threshold+1))))
    run(tool, "verify-aggregation-error", vk, receipt, changed, cp, proof,
        reject="invalid aggregation error proof")
    # Same client receipts, input shape and output shape, but no spectral direction.
    lower["columns"][0] = [0]*len(lower["columns"][0])
    for row in lower["columns"]:
        row[0] = 0
    fake = d/"fake.json"
    fake.write_text(json.dumps(lower))
    bad = d/"bad.bin"
    run(tool, "prove-minimum-rank", keys, plan, witness, fake, bad, reject="constraint")
    if bad.exists():
        raise ValueError("invalid proof emitted")
    return dict(input_rank=r, output_rank=k, round=read_json(receipt)["round"], tolerance=units/100000,
                upper_sse=upper, threshold=threshold, lower_sse=bound, proof_bytes=proof.stat().st_size,
                prove_cli_ms=ms, verify_cli_ms=verify, verified=1, threshold_swap_rejected=1,
                zero_direction_rejected=1, round_state=read_json(plan)["round_state"],
                vk_sha256=hashlib.sha256(vk.read_bytes()).hexdigest())


if __name__ == "__main__":
    root, work = map(Path, sys.argv[1:])
    with (work/"proofs.csv").open("x") as f:
        for args in [(4, 7, 35), (8, 6, 1000)]:
            row = prove(root, work, *args)
            if not f.tell():
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row, flush=True)
