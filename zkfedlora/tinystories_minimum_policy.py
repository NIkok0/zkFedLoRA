"""Counterfactual budget replay. Neither the admitted updates nor their original policies are changed."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from .aggregation_error_bench import gram_squared
from .rank_lower_bound import propose_dominance, verify_dominance
from .tinystories_aggregation_loop import CLIENTS, DENOMINATOR, WEIGHTS, error_squared, weight_sum
from .tinystories_federated_bench import adapter_from_json, read_json


def run(*args, reject=None):
    start = perf_counter()
    proc = subprocess.run(args, text=True, capture_output=True)
    elapsed = round(1000*(perf_counter()-start), 2)
    if reject:
        if proc.returncode <= 0 or reject not in proc.stderr + proc.stdout:
            raise RuntimeError(proc.stdout + proc.stderr)
    elif proc.returncode:
        raise RuntimeError(proc.stdout + proc.stderr)
    return elapsed


def study(root, work, rank):
    archive = root/f"rank-lift-audit-{rank}"
    keep = work/f"keep{rank}"
    lift = work/f"lift{rank}"
    keys = {False: work/f"keep{rank}-keys", True: root/("min-keys" if rank == 4 else "min8keys")}
    local = root/("joint-value-keys" if rank == 4 else "joint-value-rank8-keys")
    receipt = archive/"result.json"
    run(lift, "verify-decoder-round", local/"vk.bin", archive/"plan.json", archive/"submissions", receipt)
    raw = read_json(archive/"fixed-witness.json")["clients"]
    if raw != read_json(archive/"lift-witness.json")["clients"] or len(raw) != 4:
        raise ValueError("unmatched clients")
    for cid, payload in zip(CLIENTS, raw):
        if payload != read_json(archive/f"submissions/client-{cid}/step-1/adapter.json"):
            raise ValueError("wrong terminal")
    clients = [adapter_from_json(c, rank=rank) for c in raw]
    factors = [(c.b.rows, c.a.rows) for c in clients]
    target = weight_sum(clients)
    errors = []
    for mode in ("fixed", "lift"):
        candidate = adapter_from_json(read_json(archive/f"{mode}-candidate.json"), rank=rank+len(errors))
        err = error_squared(target, candidate)
        if err != gram_squared(clients, candidate, WEIGHTS):
            raise ValueError("dense mismatch")
        errors.append(err)
    for units in (20, 23, 30):
        threshold = (units * DENOMINATOR)**2 // 10**8
        lifted = errors[0] > threshold
        out = rank + int(lifted)
        mode, tool = ("lift", lift) if lifted else ("fixed", keep)
        folder = work/f"r{rank}-t{units}"
        folder.mkdir(mode=0o700)
        lower, shift = propose_dominance(target.rows, factors, out-1, threshold, client_rank=rank)
        bound = verify_dominance(factors, out-1, threshold, lower, client_rank=rank)
        if not errors[lifted] <= threshold < bound:
            raise ValueError("uncertified decision")
        plan = read_json(archive/f"{mode}-plan.json")
        plan["max_squared_residual"] = str(threshold)
        p, q, proof = [folder/name for name in ("plan.json", "lower.json", "proof.bin")]
        p.write_text(json.dumps(plan))
        q.write_text(json.dumps(lower))
        vk = keys[lifted]/"vk.bin"
        candidate = archive/f"{mode}-candidate.json"
        prove = run(tool, "prove-minimum-rank", keys[lifted], p, archive/f"{mode}-witness.json", q, proof)
        verify = run(tool, "verify-aggregation-error", vk, receipt, p, candidate, proof)
        for badkey, badplan in [(keys[not lifted]/"vk.bin", p), (vk, folder/"other.json")]:
            if badplan != p:
                badplan.write_text(json.dumps(dict(plan, max_squared_residual=str(threshold+1))))
            run(tool, "verify-aggregation-error", badkey, receipt, badplan, candidate, proof,
                reject="invalid aggregation error proof")
        print(rank, units, out, bound, flush=True)
        yield dict(client_rank=rank, round=read_json(receipt)["round"], tolerance=units/10000,
                   fixed_sse=errors[0], lifted_sse=errors[1], certified_rank=out,
                   upper_sse=errors[lifted], threshold=threshold, lower_sse=bound,
                   terms=len(lower["bounds"]), shift=shift, prove_cli_ms=prove, verify_cli_ms=verify,
                   proof_bytes=proof.stat().st_size, verified=1, wrong_key_rejected=1, threshold_swap_rejected=1,
                   round_state=plan["round_state"], vk_sha256=hashlib.sha256(vk.read_bytes()).hexdigest())


if __name__ == "__main__":
    root, work, path = map(Path, sys.argv[1:])
    with path.open("x") as f:
        for r in (4, 8):
            for row in study(root, work, r):
                if not f.tell():
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
