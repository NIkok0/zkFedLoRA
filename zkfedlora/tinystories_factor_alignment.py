"""Compare LoRA factor coordinates at a fixed first-round rank-4 weight update."""

import argparse
import csv
import math
import os
import shutil
from pathlib import Path

import numpy as np

from .aggregation_error_bench import CONFIG, candidate_for, quantized_factors, svd_factors
from .decoder_rank_bench import verify_failure
from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .decoder_smoke import matrix
from .layer import low_rank_step
from .phase5_bench import append_csv, profiled_child
from .tinystories_aggregation_loop import (
    CLIENTS, DENOMINATOR, HELDOUT, RANK, STEPS, THRESHOLD, WEIGHTS, WIDTH,
    error_squared, evaluate, finalize_round, token_windows, train_round, weight_sum,
)
from .tinystories_federated_bench import adapter_from_json, encoded, read_json
from .tinystories_projection_bench import load_training_projection, training_trace


def float_factors(adapter):
    return tuple(np.asarray(factor.rows, dtype=np.float64) / CONFIG.scale for factor in (adapter.b, adapter.a))


def transform_factors(b, a, change):
    return np.linalg.solve(change.T, b.T).T, change @ a


def coordinate_map(a, a_ref, mode):
    if mode == "orthogonal":
        u, _, vh = np.linalg.svd(a_ref @ a.T, full_matrices=False)
        change = u @ vh
    elif mode == "aligned":
        change = np.linalg.lstsq(a.T, a_ref.T, rcond=None)[0].T
    else:
        raise ValueError(f"unknown coordinate alignment: {mode}")
    if not np.isfinite(change).all() or np.linalg.cond(change) > 1e4:
        raise RuntimeError(f"ill-conditioned LoRA coordinate map: {mode}")
    return change


def first_round_variants(target, factor, balanced_raw, output):
    b, a = svd_factors(target, WEIGHTS, RANK)
    b_ref, a_ref = float_factors(factor)
    if quantized_factors(b, a) != balanced_raw:
        raise RuntimeError("SVD reconstruction differs from the audited balanced candidate")
    maps = {mode: coordinate_map(a, a_ref, mode) for mode in ("orthogonal", "aligned")}
    expected_product = b @ a
    candidates = {"factor": factor, "balanced": adapter_from_json(balanced_raw)}
    for mode, change in maps.items():
        candidates[mode] = adapter_from_json(quantized_factors(*transform_factors(b, a, change)))
    balanced = candidates["balanced"]
    weighted_balanced = balanced.b.matmul(balanced.a).map(lambda value: len(CLIENTS)*value)
    for mode, candidate in candidates.items():
        qb, qa = float_factors(candidate)
        pre_b, pre_a = (b_ref, a_ref) if mode == "factor" else (b, a)
        if mode in maps:
            pre_b, pre_a = transform_factors(b, a, maps[mode])
        pre_drift = np.linalg.norm(pre_b @ pre_a - expected_product)
        if mode != "factor" and pre_drift > 1e-12:
            raise RuntimeError("factor transform changed the floating-point rank-4 weight update")
        squared = error_squared(target, candidate)
        if mode != "factor" and squared > THRESHOLD:
            raise RuntimeError(f"{mode} candidate exceeds the original error policy")
        append_csv(output / "alignments.csv", [dict(
            variant=mode, pre_q16_drift_from_svd_frobenius=float(pre_drift),
            q16_drift_from_svd_frobenius=float(np.linalg.norm(qb @ qa - expected_product)),
            q16_drift_from_balanced_frobenius=math.sqrt(error_squared(weighted_balanced, candidate)) / DENOMINATOR,
            q16_distance_to_factor_a=float(np.linalg.norm(qa - a_ref)),
            q16_distance_to_factor_b=float(np.linalg.norm(qb - b_ref)),
            transform_condition=float(np.linalg.cond(maps[mode])) if mode in maps else "",
            transform_orthogonality_error=float(np.linalg.norm(maps[mode].T @ maps[mode] - np.eye(RANK))) if mode in maps else "",
            integer_squared_residual=squared, aggregate_frobenius_error=math.sqrt(squared) / DENOMINATOR,
        )])
    return candidates


def last_round_terminal_adapters(source):
    return [adapter_from_json(read_json(source / f"submissions/client-{client}/step-{STEPS-1}/adapter.json"))
            for client in CLIENTS]


def replay_round_two(model, projection, base, start, train):
    terminals = []
    for client in CLIENTS:
        state = start
        for ids in train[client][STEPS:]:
            _, x, g = training_trace(model, projection, ids, state)
            state = low_rank_step(CONFIG, base, state, x, g).result.updated
        terminals.append(state)
    return terminals


def main(args):
    if not 1 <= args.proof_workers <= args.threads:
        raise ValueError("expected at least one thread per proof worker")
    args.work.mkdir()
    args.output.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads), "ZKFED_ROUND_VERIFY_WORKERS": "2",
           "ZKFED_ROUND_REUSE_PARAMETERS": "1"}
    proof_env = {**env, "GOMAXPROCS": str(args.threads // args.proof_workers)}
    vk, agg_vk = args.local_keys / "vk.bin", args.agg_keys / "vk.bin"

    def command(name, *values):
        return profiled_child([str(args.tool), name, *map(str, values)], env)

    def prove(statement, witness, bundle):
        return profiled_child([str(args.tool), "prove-linked", str(args.local_keys),
                               str(statement), str(witness), str(bundle)], proof_env)

    meta = read_json(args.previous_results / "environment.json")
    for key, path in dict(checkpoint_sha256=args.model / "pytorch_model.bin", tokenizer_sha256=args.model / "tokenizer.json",
                          dataset_sha256=args.dataset, local_vk_sha256=vk, gram_vk_sha256=agg_vk).items():
        if meta[key] != sha256(path):
            raise RuntimeError(f"previous experiment input differs at {key}")
    genesis, chain = args.source / "genesis.json", args.source / "chain-schedule.json"
    for source_mode, name, inputs in (
        ("factor", "verify-decoder-chain", (vk, genesis, chain)),
        ("gram", "verify-aggregation-chain", (vk, agg_vk, genesis, chain, THRESHOLD)),
    ):
        report, elapsed, _ = command(name, *inputs, args.source / source_mode)
        if "ACCEPT CHAIN 2 rounds" not in report:
            raise RuntimeError("previous chain did not pass fresh verification")
        append_csv(args.output / "chain_audits.csv", [dict(variant=source_mode, origin="reused", audit_ms=elapsed, accepted=1)])
    model, tokenizer, projection, versions = load_training_projection(args.model, args.threads)
    train, heldout = token_windows(args.dataset, tokenizer, args.work)
    if sha256(args.work / "data_windows.csv") != sha256(args.previous_results / "data_windows.csv"):
        raise RuntimeError("train or held-out windows differ from the previous experiment")
    gram_r1, factor_r1 = (args.source / mode / "round-1" for mode in ("gram", "factor"))
    if read_json(gram_r1 / "result.json") != read_json(factor_r1 / "result.json"):
        raise RuntimeError("baseline chains do not share a first-round receipt")
    base_path = args.source / "base.json"
    base = matrix(read_json(base_path), WIDTH)
    terminals_r1 = last_round_terminal_adapters(gram_r1)
    target_r1 = weight_sum(terminals_r1)
    factor = adapter_from_json(read_json(factor_r1 / "candidate.json"))
    candidates = first_round_variants(target_r1, factor, read_json(gram_r1 / "candidate.json"), args.output)
    with (args.previous_results / "heldout_losses.csv").open(newline="", encoding="utf-8") as source:
        previous_losses = list(csv.DictReader(source))
    nll = {}
    stores = {"factor": "factor", "balanced": "gram"}
    for mode, start in candidates.items():
        nll[mode, 1] = evaluate(model, projection, start, heldout)
        if mode in stores:
            store = stores[mode]
            finish = adapter_from_json(read_json(args.source / store / "round-2" / "candidate.json"))
            nll[mode, 2] = evaluate(model, projection, finish, heldout)
            for number in (1, 2):
                expected = [float(row[f"{store}_round{number}_nll"]) for row in previous_losses]
                np.testing.assert_allclose(nll[mode, number], expected, rtol=0, atol=1e-12)
        else:
            terminals = replay_round_two(model, projection, base, start, train)
            target = weight_sum(terminals)
            finish = adapter_from_json(candidate_for(target, WEIGHTS, RANK))
            nll[mode, 2] = evaluate(model, projection, finish, heldout)
        print(f"{mode}: round-1 NLL {nll[mode, 1].mean():.8f}; round-2 NLL {nll[mode, 2].mean():.8f}", flush=True)

    aligned_root = args.work / "aligned"
    first, second, third = (aligned_root / f"round-{number}" for number in (1, 2, 3))
    for directory in (first, second, third):
        directory.mkdir(parents=True)
    for name in ("plan.json", "result.json"):
        shutil.copyfile(gram_r1 / name, first / name)
    shutil.copytree(gram_r1 / "submissions", first / "submissions")
    private = args.work / "private"
    def aligned_candidate(target, weights, rank):
        if target != target_r1 or weights != WEIGHTS or rank != RANK:
            raise RuntimeError("alignment applies to the audited first-round inputs")
        return encoded(candidates["aligned"])

    start, r1 = finalize_round(command, args.local_keys, args.agg_keys, base_path, first, private / "r1",
                               args.source / "schedule-2.json", second / "plan.json", terminals_r1,
                               "gram", candidate_builder=aligned_candidate)
    print("Aligned round 1 certificate accepted; training from the authorized round-2 adapter", flush=True)
    plan = read_json(second / "plan.json")
    if (plan["initial_adapter"], plan["parent_state"]) != (r1["selected_adapter"], r1["selected_state"]):
        raise RuntimeError("authorized aligned checkpoint was not rebound for round 2")
    terminals_r2 = train_round(command, prove, args.proof_workers, model, projection, base, start, train, plan,
                               second, private / "r2", args.output, "aligned")
    finish, r2 = finalize_round(command, args.local_keys, args.agg_keys, base_path, second, private / "r2",
                                args.source / "schedule-3.json", third / "plan.json", terminals_r2, "gram")
    np.testing.assert_allclose(evaluate(model, projection, finish, heldout), nll["aligned", 2], rtol=0, atol=1e-12)
    report, elapsed, _ = command("verify-aggregation-chain", vk, agg_vk, genesis, chain, THRESHOLD, aligned_root)
    if f"ACCEPT CHAIN 2 rounds, head round 2 state {r2['selected_state']}" not in report:
        raise RuntimeError("independent aligned chain audit rejected")
    append_csv(args.output / "chain_audits.csv", [dict(variant="aligned", origin="new", audit_ms=elapsed, accepted=1)])

    for name, command_args, reason in (
        ("balanced_certificate_on_aligned_candidate",
         ("verify-aggregation-error", agg_vk, first / "result.json", first / "aggregation-plan.json",
          first / "candidate.json", gram_r1 / "aggregation-proof.bin"), "invalid aggregation error proof"),
        ("balanced_round_two_on_aligned_plan",
         ("verify-decoder-round", vk, second / "plan.json", args.source / "gram/round-2/submissions",
          args.source / "gram/round-2/result.json"), "local_step_0_unauthorized_statement"),
    ):
        verify_failure([str(args.tool), *map(str, command_args)], env, reason)
        append_csv(args.output / "negative_checks.csv", [dict(case=name, rejected=1)])

    append_csv(args.output / "verified_rounds.csv", [{**r, "branch": "aligned", "heldout_nll": float(nll["aligned", r["round"]].mean())}
                                                   for r in (r1, r2)])
    append_csv(args.output / "heldout_losses.csv", [
        dict(window=i, **{f"{mode}_round{number}_nll": float(values[i]) for (mode, number), values in nll.items()})
        for i in range(HELDOUT)
    ])
    append_csv(args.output / "comparison.csv", [
        dict(variant=mode, evidence=("numeric_control" if mode == "orthogonal" else "audited_chain"),
             round1_nll=float(nll[mode, 1].mean()), round2_nll=float(nll[mode, 2].mean()),
             round2_diff_vs_factor=float((nll[mode, 2] - nll["factor", 2]).mean()),
             round2_diff_vs_balanced=float((nll[mode, 2] - nll["balanced", 2]).mean()))
        for mode in candidates
    ])
    write_json(args.output / "environment.json", {
        **meta, **versions, "executable_sha256": sha256(args.tool), "numpy": np.__version__,
        "gomaxprocs": args.threads, "proof_workers": args.proof_workers,
        "source_genesis_sha256": sha256(genesis), "source_data_windows_sha256": sha256(args.work / "data_windows.csv"),
        "source_round1_admission_state": read_json(gram_r1 / "result.json")["state_digest"],
        "alignment": "invertible least-squares map matches factor-mean A; B uses its inverse; quantize afterward",
        "orthogonal_control": "orthogonal Procrustes to the same reference A, evaluated numerically",
        "round2_svd_aggregation": "all SVD variants use unaligned, balanced SVD for the round-2 output",
    })
    print("Verified the full aligned chain and rejected both cross-branch substitutions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("tool", "local-keys", "agg-keys", "model", "dataset", "source", "previous-results", "work", "output"):
        parser.add_argument(f"--{flag}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--proof-workers", type=int, default=2)
    main(parser.parse_args())
