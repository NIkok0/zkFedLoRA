"""Benchmark Gram vs joint minimum-rank proofs on two previously admitted rounds.

The verifier must independently pin the minimum-rank VK. The same plan hash
and Groth16 wire format are intentional, not a change to the historical VK.
"""
import os
from statistics import median
import shutil
import sys
from pathlib import Path

from .decoder_rank_bench import verify_failure
from .tinystories_alignment_long_horizon import csv_rows
from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .phase5_bench import append_csv, profiled_child
from .rank_lower_bound import propose_dominance, verify_dominance
from .tinystories_aggregation_loop import CLIENTS, THRESHOLD, weight_sum
from .tinystories_federated_bench import adapter_from_json, read_json


def run(root, work, output):
    work.mkdir()
    output.mkdir()
    tool = root/"minimum"
    env = dict(os.environ, GOMAXPROCS="8", ZKFED_ROUND_REUSE_PARAMETERS="1")
    def command(*args):
        return profiled_child([str(tool), *map(str, args)], env)

    for seed, folder, number, source in (
        (20261214, "svd-chain", 1, "svd-chain/v_proj/round-1/private/aggregation-witness.json"),
        (20261211, "transition2", 3, "rank-lift-audit-4/lift-witness.json"),
    ):
        base = root/folder
        d = work/str(seed)
        shutil.copytree(base/"v_proj"/f"round-{number}", d)
        receipt, plan, candidate = d/"result.json", d/"aggregation-plan.json", d/"candidate.json"
        witness = root/source
        data = read_json(witness)
        clients = [adapter_from_json(v) for v in data["clients"]]
        if data["candidate"] != read_json(candidate) or len(clients) != len(CLIENTS):
            raise ValueError("historical witness mismatch")
        for client, payload in zip(CLIENTS, data["clients"]):
            if payload != read_json(d/f"submissions/client-{client}/step-1/adapter.json"):
                raise ValueError("not the admitted update")
        factors = [(a.b.rows, a.a.rows) for a in clients]
        lower, shift = propose_dominance(weight_sum(clients).rows, factors, 4, THRESHOLD)
        bound = verify_dominance(factors, 4, THRESHOLD, lower)
        write_json(d/"lower.json", lower)
        proof = d/"aggregation-proof.bin"
        proof.unlink()
        for trial in range(3):
            for joint in ([False, True] if trial != 1 else [True, False]):
                keys = root/("min-keys" if joint else "rank-lift-keys-5")
                op = "prove-minimum-rank" if joint else "prove-aggregation-error"
                extra = [d/"lower.json"] if joint else []
                raw = d/f"{op}-{trial}.bin"
                _, prove, _ = command(op, keys, plan, witness, *extra, raw)
                _, verify, _ = command("verify-aggregation-error", keys/"vk.bin", receipt, plan, candidate, raw)
                append_csv(output/"timings.csv", [dict(seed=seed, round=number, trial=trial, joint=int(joint),
                           prove_ms=prove, verify_ms=verify, proof_bytes=raw.stat().st_size,
                           vk_sha256=sha256(keys/"vk.bin"))])
                print(seed, op, trial, round(prove), flush=True)
        shutil.copyfile(d/"prove-minimum-rank-2.bin", proof)
        nxt = d/"successor.json"
        command("plan-next-lifted-round", root/"joint-value-keys/vk.bin", root/"min-keys/vk.bin",
                d/"plan.json", d, base/f"schedule-{number+1}.json", THRESHOLD, nxt)
        if read_json(nxt) != read_json(base/"v_proj"/f"round-{number+1}/plan.json"):
            raise ValueError("unexpected successor")
        append_csv(output/"authorization.csv", [dict(seed=seed, round=number, shift=shift,
                   columns=len(lower["bounds"])+4, lower=bound, threshold=THRESHOLD,
                   successor=read_json(nxt)["initial_adapter"], plan_sha256=sha256(plan))])


    check_results(root, work, output)


def check_results(root, work, output):
    rows = csv_rows(output/"timings.csv")
    env = dict(os.environ, GOMAXPROCS="8")
    negative = []
    for seed in ("20261214", "20261211"):
        d = work/seed
        plan = d/"aggregation-plan.json"
        changed = d/"changed.json"
        write_json(changed, dict(read_json(plan), max_squared_residual=str(THRESHOLD+1)))
        for label, key, statement, proof in (
            ("upper_as_joint", "min-keys", plan, "prove-aggregation-error-0.bin"),
            ("joint_as_upper", "rank-lift-keys-5", plan, "aggregation-proof.bin"),
            ("changed_threshold", "min-keys", changed, "aggregation-proof.bin"),
        ):
            verify_failure(list(map(str, [root/"minimum", "verify-aggregation-error", root/key/"vk.bin",
                                          d/"result.json", statement, d/"candidate.json", d/proof])),
                           env, "invalid aggregation error proof")
            negative.append(dict(seed=seed, case=label, rejected=1))
    append_csv(output/"negative_checks.csv", negative)
    for kind in ("0", "1"):
        subset = [r for r in rows if r["joint"] == kind]
        if len(subset) != 6:
            raise RuntimeError("incomplete paired benchmark")
        append_csv(output/"summary.csv", [dict(joint=kind, samples=len(subset),
                   median_prove_ms=median(float(r["prove_ms"]) for r in subset),
                   median_verify_ms=median(float(r["verify_ms"]) for r in subset),
                   max_bytes=max(int(r["proof_bytes"]) for r in subset))])


if __name__ == "__main__":
    run(*(Path(s).resolve() for s in sys.argv[1:]))
