"""Check the strict boundary on the archived 8->9 target, using two positive bounds."""
import os
import sys
from pathlib import Path

import numpy as np

from .decoder_rank_bench import verify_failure
from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .phase5_bench import profiled_child
from .rank_lower_bound import verify_dominance
from .tinystories_aggregation_loop import THRESHOLD, weight_sum
from .tinystories_federated_bench import adapter_from_json, read_json


def run(root, work, output):
    work.mkdir()
    base = root/"rank-lift-audit-8"
    key = root/"min8keys2"
    witness, plan = base/"lift-witness.json", base/"lift-plan.json"
    clients = [adapter_from_json(c, rank=8) for c in read_json(witness)["clients"]]
    factors = [(c.b.rows, c.a.rows) for c in clients]
    _, singular, vt = np.linalg.svd(weight_sum(clients).rows)
    second = int(singular[9]**2/2)
    if not 1 < second < THRESHOLD:
        raise ValueError("unsuitable boundary fixture")
    for bits in range(10, 27):
        columns = np.rint(vt[:10].T*(1 << bits)).astype(np.int64).tolist()
        upper = dict(columns=columns, bounds=[THRESHOLD-second+1, second])
        try:
            verify_dominance(factors, 8, THRESHOLD, upper)
            break
        except ValueError:
            continue
    else:
        raise ValueError("no two-term witness")
    env = dict(os.environ, GOMAXPROCS="4")
    lower = work/"lower.json"
    write_json(lower, upper)
    cmd = list(map(str, [root/"two8", "prove-minimum-rank", key, plan, witness, lower]))
    proof = work/"proof.bin"
    profiled_child([*cmd, str(proof)], env)
    profiled_child(list(map(str, [root/"two8", "verify-aggregation-error", key/"vk.bin",
                                  base/"result.json", plan, base/"lift-candidate.json", proof])), env)
    equal = dict(columns=columns, bounds=[THRESHOLD-second, second])
    # Both matrix inequalities remain valid. Only the sum gate should reject.
    verify_dominance(factors, 8, THRESHOLD-1, equal)
    write_json(lower, equal)
    bad = work/"invalid.bin"
    verify_failure([*cmd, str(bad)], env, "constraint")
    if bad.exists():
        raise RuntimeError("proof emitted for equality")
    write_json(output/"boundary.json", dict(seed=20261212, round=5, rank=8, terms=2, shift=bits,
               threshold=THRESHOLD, verified_sum=sum(upper["bounds"]), rejected_sum=sum(equal["bounds"]),
               proof_bytes=proof.stat().st_size, vk_sha256=sha256(key/"vk.bin")))


if __name__ == "__main__":
    run(*(Path(s).resolve() for s in sys.argv[1:]))
