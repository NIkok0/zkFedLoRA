"""Compare Dense and Gram-based aggregation proofs on audited TinyStories rounds."""

import argparse
import copy
import json
import math
import os
from pathlib import Path

import numpy as np

from .arithmetic import Matrix, StepConfig
from .decoder_bridge_bench import key_domain_cardinality
from .decoder_rank_bench import CONSTRAINTS, verify_failure
from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .decoder_smoke import flatten
from .phase5_bench import append_csv, profiled_child
from .tinystories_federated_bench import adapter_from_json, encoded, read_json
from .tinystories_projection_bench import RANK, WIDTH


MODES = ("dense", "low-rank")
WEIGHTS = (1, 1)
TOLERANCE_DENOMINATOR = 500
CONFIG = StepConfig()


def svd_factors(target: Matrix, weights=WEIGHTS, rank=RANK):
    mean = np.asarray(target.rows, dtype=np.float64) / (sum(weights) * CONFIG.scale**2)
    u, singular, vh = np.linalg.svd(mean, full_matrices=False)
    sigma = np.sqrt(singular[:rank])
    return u[:, :rank] * sigma, sigma[:, None] * vh[:rank]


def quantized_factors(b, a) -> dict:
    return {name: np.floor(values * CONFIG.scale + 0.5).astype(np.int64).ravel().tolist()
            for name, values in (("a", a), ("b", b))}


def candidate_for(target: Matrix, weights=WEIGHTS, rank=RANK) -> dict:
    return quantized_factors(*svd_factors(target, weights, rank))


def gram_squared(adapters, candidate, weights=WEIGHTS) -> int:
    terms = [*adapters, candidate]
    weights = (*weights, -sum(weights))
    u = Matrix(tuple(tuple(v * w for adapter, w in zip(terms, weights, strict=True) for v in adapter.b.rows[row])
                     for row in range(candidate.b.shape[0])))
    v = Matrix(tuple(row for adapter in terms for row in adapter.a.rows))
    return sum(a * b for a, b in zip(flatten(u.transpose().matmul(u)), flatten(v.matmul(v.transpose())), strict=True))


def main(args: argparse.Namespace) -> None:
    tool, keys, source, source_key, work, output = (
        getattr(args, name).resolve() for name in ("tool", "keys", "source", "source_key", "work", "output")
    )
    if args.threads < 1:
        raise ValueError("thread count must be positive")
    work.mkdir()
    output.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads), "ZKFED_ROUND_VERIFY_WORKERS": "2",
           "ZKFED_ROUND_REUSE_PARAMETERS": "1"}

    def command(name, *values):
        return profiled_child([str(tool), name, *map(str, values)], env)

    counts = {}
    for mode in MODES:
        report, _, _ = command("decoder-constraints", keys / mode)
        match = CONSTRAINTS.search(report)
        if not match or int(match[1]) != RANK:
            raise RuntimeError("unexpected aggregation proof key dimensions")
        counts[mode] = int(match[2])

    source_audit, _, _ = command("audit-decoder-store", source_key, source / "genesis.json",
                                  source / "chain-schedule.json", source / "store")
    if "ACCEPT STORE 2 rounds" not in source_audit:
        raise RuntimeError("expected the independently audited two-round TinyStories experiment")
    snapshots = sorted((source / "store" / "snapshots").iterdir(),
                       key=lambda d: read_json(d / "result.json")["round"])
    if len(snapshots) != 2:
        raise RuntimeError("expected two TinyStories snapshots")
    denominator = sum(WEIGHTS) * CONFIG.scale**2
    threshold = denominator**2 // TOLERANCE_DENOMINATOR**2

    for snapshot in snapshots:
        receipt_path = snapshot / "result.json"
        receipt = read_json(receipt_path)
        round_id = receipt["round"]
        case = work / f"round-{round_id}"
        case.mkdir()
        clients = [read_json(snapshot / "submissions" / f"client-{entry['client_id']}" / "step-1" / "adapter.json")
                   for entry in receipt["accepted"]]
        if len(clients) != len(WEIGHTS):
            raise RuntimeError("expected two admitted TinyStories clients")
        adapters = [adapter_from_json(raw) for raw in clients]
        first, second = [adapter.b.matmul(adapter.a).map(lambda v: weight * v)
                         for adapter, weight in zip(adapters, WEIGHTS, strict=True)]
        target = first.add(second)
        candidate_raw = candidate_for(target)
        candidate = adapter_from_json(candidate_raw)
        residual = target.add(candidate.b.matmul(candidate.a).map(lambda v: -sum(WEIGHTS) * v))
        squared = sum(v*v for v in flatten(residual))
        if not 0 < squared <= threshold or squared != gram_squared(adapters, candidate):
            raise RuntimeError("reference implementations disagree or candidate exceeds the authorized error")
        candidate_path = case / "candidate.json"
        write_json(candidate_path, candidate_raw)
        witness = case / "witness.json"
        write_json(witness, {"clients": clients, "candidate": encoded(candidate)})
        plans = {}
        for name, bound in (("common", threshold), ("exact", squared), ("one_below", squared - 1)):
            path = plans[name] = case / f"{name}.json"
            command("plan-aggregation-error", receipt_path, candidate_path, *WEIGHTS, bound, path)
        append_csv(output / "squared_residuals.csv", [
            dict(round=round_id, state=receipt["state_digest"], dense_squared=squared, gram_squared=squared,
                 common_threshold=threshold, frobenius_error=math.sqrt(squared) / denominator,
                 authorized_tolerance=1 / TOLERANCE_DENOMINATOR, plan_sha256=sha256(plans["common"]),
                 witness_sha256=sha256(witness)),
        ])

        def verify(mode, plan, proof, candidate_file=candidate_path):
            return [str(tool), "verify-aggregation-error", str(keys / mode / "vk.bin"), str(receipt_path),
                    str(plan), str(candidate_file), str(proof)]

        for mode in MODES if round_id == 1 else MODES[::-1]:
            key_path = keys / mode
            for name in ("common", "exact"):
                proof = case / f"{mode}-{name}.proof"
                _, prove_ms, _ = command("prove-aggregation-error", key_path, plans[name], witness, proof)
                result, verify_ms, _ = profiled_child(verify(mode, plans[name], proof), env)
                if f"ACCEPT AGGREGATION ERROR {receipt['state_digest']}" not in result:
                    raise RuntimeError("unexpected proof verifier output")
                append_csv(output / "proof_trials.csv", [
                    dict(round=round_id, mode=mode, case=name, plan_sha256=sha256(plans[name]),
                         proof_bytes=proof.stat().st_size, prove_cold_ms=prove_ms, verify_ms=verify_ms),
                ])
            rejected = case / f"{mode}-below.proof"
            verify_failure([str(tool), "prove-aggregation-error", str(key_path), str(plans["one_below"]),
                            str(witness), str(rejected)], env, "constraint")
            if rejected.exists():
                raise RuntimeError("rejected threshold published a proof")
            common_proof = case / f"{mode}-common.proof"
            verify_failure(verify(mode, plans["one_below"], common_proof), env, "invalid aggregation error proof")
            changed = case / f"{mode}-weight.json"
            plan = read_json(plans["common"])
            changed_plan = copy.deepcopy(plan)
            changed_plan["clients"][0]["weight"] += 1
            write_json(changed, changed_plan)
            verify_failure(verify(mode, changed, common_proof), env, "invalid aggregation error proof")
            changed_plan = copy.deepcopy(plan)
            changed_plan["clients"][0]["adapter_digest"] = plan["clients"][1]["adapter_digest"]
            write_json(changed, changed_plan)
            verify_failure(verify(mode, changed, common_proof), env, "plan differs from the audited round clients")
            changed_adapter = case / f"{mode}-candidate.json"
            changed_candidate = encoded(candidate)
            changed_candidate["a"][0] += 1
            write_json(changed_adapter, changed_candidate)
            verify_failure(verify(mode, plans["common"], common_proof, changed_adapter), env, "authorized candidate")
            for name in ("prove_below_bound", "reuse_under_smaller_bound", "changed_weight",
                         "changed_audited_adapter", "changed_candidate"):
                append_csv(output / "negative_checks.csv", [dict(round=round_id, mode=mode, case=name, rejected=1)])
        print(f"Round {round_id}: both circuits agreed at the common, exact, and one-below thresholds", flush=True)
    metadata = dict(width=WIDTH, client_rank=RANK, candidate_rank=RANK, weights=WEIGHTS,
                    authorized_frobenius_tolerance=1 / TOLERANCE_DENOMINATOR, gomaxprocs=args.threads,
                    numpy=np.__version__, constraints=counts, executable_sha256=sha256(tool), source_vk_sha256=sha256(source_key),
                    source_genesis_sha256=sha256(source / "genesis.json"),
                    fft_domains={mode: key_domain_cardinality(keys / mode / "pk.bin") for mode in MODES},
                    vk_sha256={mode: sha256(keys / mode / "vk.bin") for mode in MODES})
    (output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tool", "keys", "source", "source-key", "work", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
