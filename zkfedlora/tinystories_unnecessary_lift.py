"""At tolerance .003 the original rank is feasible. Test a needless upgrade."""
import csv
import json
from pathlib import Path
import sys

from .tinystories_federated_bench import read_json
from .tinystories_minimum_policy import run


def check(root, work, rank):
    src = root/f"rank-lift-audit-{rank}"
    keep, lift = work/f"keep{rank}", work/f"lift{rank}"
    same = work/f"r{rank}-t30"
    receipt = src/"result.json"
    run(keep, "verify-aggregation-error", work/f"keep{rank}-keys/vk.bin", receipt,
        same/"plan.json", src/"fixed-candidate.json", same/"proof.bin")
    fixed = read_json(same/"plan.json")
    plan = read_json(src/"lift-plan.json")
    if any(plan[k] != fixed[k] for k in ("round_state", "clients")):
        raise ValueError("different client sets")
    plan["max_squared_residual"] = fixed["max_squared_residual"]
    p = same/"unnecessary.json"
    p.write_text(json.dumps(plan))
    keys = root/f"rank-lift-keys-{rank+1}"
    minimum = root/("min-keys" if rank == 4 else "min8keys")
    proof = same/"upper-only.bin"
    run(lift, "prove-aggregation-error", keys, p, src/"lift-witness.json", proof)
    args = [receipt, p, src/"lift-candidate.json", proof]
    run(lift, "verify-aggregation-error", keys/"vk.bin", *args)
    run(lift, "verify-aggregation-error", minimum/"vk.bin", *args, reject="invalid aggregation error proof")
    # Keep the authentic directions. Force the claimed spectral sum just
    # above the relaxed threshold. Only a spectral margin can now fail.
    lower = read_json(work/f"r{rank}-t20/lower.json")
    threshold = int(plan["max_squared_residual"])
    lower["bounds"][0] += threshold+1-sum(lower["bounds"])
    fake, bad = same/"forged.json", same/"forged.bin"
    fake.write_text(json.dumps(lower))
    run(lift, "prove-minimum-rank", minimum, p, src/"lift-witness.json", fake, bad, reject="constraint")
    if bad.exists():
        raise ValueError("invalid certificate emitted")
    return dict(client_rank=rank, claimed_rank=rank+1, tolerance=0.003, threshold=threshold,
                fixed_minimum_verified=1, lifted_upper_verified=1, upper_as_minimum_rejected=1,
                forged_sum=sum(lower["bounds"]), forged_minimum_rejected=1, round_state=plan["round_state"])


if __name__ == "__main__":
    root, work, path = map(Path, sys.argv[1:])
    with path.open("x") as f:
        for r in (4, 8):
            row = check(root, work, r)
            if not f.tell():
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
