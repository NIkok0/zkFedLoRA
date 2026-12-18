"""Recertify the archived standalone v_proj 8->9 lift with one tail term."""
import os
import sys
from pathlib import Path

from .decoder_rank_bench import verify_failure
from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .phase5_bench import append_csv, profiled_child
from .rank_lower_bound import propose_dominance, verify_dominance
from .tinystories_aggregation_loop import CLIENTS, THRESHOLD, WEIGHTS, error_squared, weight_sum
from .tinystories_federated_bench import adapter_from_json, read_json
from .aggregation_error_bench import gram_squared


def run(root, work, output):
    work.mkdir()
    env = dict(os.environ, GOMAXPROCS="4", ZKFED_ROUND_REUSE_PARAMETERS="1")
    tool = root/"minimum8"
    def command(*args):
        return profiled_child([str(tool), *map(str, args)], env)

    d = root/"rank-lift-audit-8"
    receipt, plan, candidate, witness = [d/f"{s}.json" for s in
                                        ("result", "lift-plan", "lift-candidate", "lift-witness")]
    command("verify-decoder-round", root/"joint-value-rank8-keys/vk.bin", d/"plan.json", d/"submissions", receipt)
    data = read_json(witness)
    if (read_json(plan)["max_squared_residual"] != str(THRESHOLD)
            or [c["client_id"] for c in read_json(receipt)["accepted"]] != list(CLIENTS)):
        raise ValueError("wrong archived policy")
    clients = [adapter_from_json(c, rank=8) for c in data["clients"]]
    factors = [(c.b.rows, c.a.rows) for c in clients]
    target = weight_sum(clients)
    lower, shift = propose_dominance(target.rows, factors, 8, THRESHOLD)
    if len(lower["bounds"]) != 1:
        raise ValueError("single-term circuit insufficient")
    bound = verify_dominance(factors, 8, THRESHOLD, lower)
    value = adapter_from_json(read_json(candidate), rank=9)
    squared = error_squared(target, value)
    if squared != gram_squared(clients, value, WEIGHTS) or not squared <= THRESHOLD < bound:
        raise ValueError("inconsistent integer residual")
    write_json(work/"lower.json", lower)
    rows = []
    for trial in range(3):
        for joint in ([False, True] if trial != 1 else [True, False]):
            key = root/("min8keys" if joint else "rank-lift-keys-9")
            proof = work/f"proof-{trial}-{joint}.bin"
            op = "prove-minimum-rank" if joint else "prove-aggregation-error"
            extra = [work/"lower.json"] if joint else []
            _, prove, _ = command(op, key, plan, witness, *extra, proof)
            _, verify, _ = command("verify-aggregation-error", key/"vk.bin", receipt, plan, candidate, proof)
            other = root/("rank-lift-keys-9" if joint else "min8keys")
            verify_failure(list(map(str, [tool, "verify-aggregation-error", other/"vk.bin", receipt,
                                         plan, candidate, proof])), env, "invalid aggregation error proof")
            rows.append(dict(seed=20261212, round=5, standalone=1, trial=trial, joint=int(joint),
                             lower_check=bound, shift=shift, threshold=THRESHOLD, upper=squared,
                             prove_ms=prove, verify_ms=verify, proof_bytes=proof.stat().st_size,
                             key_swap_rejected=1, vk_sha256=sha256(key/"vk.bin")))
            print(trial, joint, prove, flush=True)
    append_csv(output/"rank8.csv", rows)


if __name__ == "__main__":
    run(*(Path(s).resolve() for s in sys.argv[1:]))
