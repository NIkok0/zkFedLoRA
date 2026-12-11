"""Replicate factor alignment across disjoint TinyStories training draws."""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from .aggregation_error_bench import CONFIG, gram_squared, quantized_factors, svd_factors
from .decoder_rank_bench import verify_failure
from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .decoder_smoke import flatten, matrix
from .layer import Adapter, low_rank_step
from .phase5_bench import append_csv, profiled_child
from .tinystories_aggregation_loop import (
    CLIENTS, DENOMINATOR, HELDOUT, RANK, STEPS, THRESHOLD, WEIGHTS, WIDTH, error_squared, evaluate,
    factor_average, finalize_round, train_round, weight_sum,
)
from .tinystories_factor_alignment import coordinate_map, float_factors, last_round_terminal_adapters, transform_factors
from .tinystories_federated_bench import adapter_from_json, encoded, read_json
from .tinystories_projection_bench import (
    DATA_REVISION, LAYER, MODEL_REVISION, POSITIONS, load_training_projection, quantize, training_trace,
)


ROUNDS = 3
SPLITS = 12
PARTITION_SEED = 20261211
INITIAL_SEEDS = tuple(range(PARTITION_SEED, PARTITION_SEED + SPLITS))
AUDIT_SEED = INITIAL_SEEDS[0]
MODES = ("factor", "balanced", "orthogonal", "aligned")


def data_partitions(dataset, tokenizer, output):
    stories = dataset.read_text(encoding="utf-8").split("<|endoftext|>")
    seen = set()

    def distinct(start, stop, limit):
        group = []
        for row in range(start, min(stop, len(stories))):
            ids = tuple(tokenizer.encode(stories[row].strip(), add_special_tokens=False)[:POSITIONS + 1])
            if len(ids) == POSITIONS + 1 and ids not in seen:
                seen.add(ids)
                group.append((row, ids))
            if len(group) == limit:
                break
        return group

    heldout = distinct(1000, len(stories), HELDOUT)
    if len(heldout) != HELDOUT:
        raise RuntimeError("insufficient held-out windows")
    rng = np.random.default_rng(PARTITION_SEED)
    per_draw = ROUNDS * STEPS
    draws = {seed: {} for seed in INITIAL_SEEDS}
    records = []

    def record(split, client, seed, windows):
        for slot, (row, ids) in enumerate(windows):
            records.append(dict(split=split, seed=seed, client=client, slot=slot, dataset_row=row,
                                window_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest()))

    record("heldout", "", "", heldout)
    for i, client in enumerate(CLIENTS):
        pool = distinct(250*i, 250*(i+1), 250)
        indices = rng.choice(len(pool), SPLITS * per_draw, replace=False)
        for j, seed in enumerate(INITIAL_SEEDS):
            accepted = [pool[k] for k in indices[j*per_draw:(j+1)*per_draw]]
            record("train", client, seed, accepted)
            draws[seed][client] = [ids for _, ids in accepted]
    append_csv(output / "data_windows.csv", records)
    return draws, [ids for _, ids in heldout]


def initial_adapter(seed):
    import torch

    generator = torch.Generator().manual_seed(seed)
    a = torch.randn((RANK, WIDTH), generator=generator, dtype=torch.float64) * 0.05
    b = torch.randn((WIDTH, RANK), generator=generator, dtype=torch.float64) * 0.03
    return Adapter(matrix(quantize(a, CONFIG.scale), WIDTH), matrix(quantize(b, CONFIG.scale), RANK))


def numeric_terminals(model, projection, base, adapter, train, number):
    traces = []
    for client in CLIENTS:
        current = adapter
        for ids in train[client][(number-1)*STEPS:number*STEPS]:
            _, x, g = training_trace(model, projection, ids, current)
            current = low_rank_step(CONFIG, base, current, x, g).result.updated
        traces.append(current)
    return traces


def aggregate(mode, terminals):
    target = weight_sum(terminals)
    rank = terminals[0].a.shape[0]
    reference = adapter_from_json(factor_average(terminals), rank=rank)
    drift = 0.0
    if mode == "factor":
        candidate = reference
    else:
        b, a = svd_factors(target, WEIGHTS, rank)
        product = b @ a
        if mode != "balanced":
            _, a_ref = float_factors(reference)
            b, a = transform_factors(b, a, coordinate_map(a, a_ref, mode))
            drift = float(np.linalg.norm(b @ a - product))
            if drift > 1e-12:
                raise RuntimeError("coordinate change moved the pre-quantization weight update")
        candidate = adapter_from_json(quantized_factors(b, a), rank=rank)
    squared = error_squared(target, candidate)
    if squared != gram_squared(terminals, candidate, WEIGHTS):
        raise RuntimeError("the integer Dense and Gram residuals differ")
    return candidate, squared, drift


def experiment(model, projection, base, seed, train, heldout, output, *, rounds=ROUNDS, modes=MODES):
    initial = initial_adapter(seed)
    initial_nll = float(evaluate(model, projection, initial, heldout).mean())
    starts = dict.fromkeys(modes, initial)
    results, aligned = [], []
    for number in range(1, rounds+1):
        shared = numeric_terminals(model, projection, base, initial, train, number) if number == 1 else None
        for mode, start in starts.items():
            terminals = shared if number == 1 else numeric_terminals(model, projection, base, start, train, number)
            candidate, squared, drift = aggregate(mode, terminals)
            starts[mode] = candidate
            nll = float(evaluate(model, projection, candidate, heldout).mean())
            results.append(dict(
                seed=seed, round=number, variant=mode, initial_nll=initial_nll, heldout_nll=nll,
                delta_nll_vs_initial=nll-initial_nll, integer_squared_residual=squared,
                aggregate_frobenius_error=math.sqrt(squared)/DENOMINATOR,
                within_original_bound=int(squared <= THRESHOLD), pre_q16_coordinate_drift=drift,
            ))
            if mode == "aligned":
                aligned.append((terminals, candidate, nll, squared))
    append_csv(output / "per_split.csv", results)
    print(f"Seed {seed}: final NLL " + ", ".join(f"{r['variant']}={r['heldout_nll']:.8f}" for r in results[-len(modes):]),
          flush=True)
    return results, aligned


def summarize(results, output, *, rounds=ROUNDS, modes=MODES):
    by_case = defaultdict(list)
    for row in results:
        by_case[row["round"], row["variant"]].append(row)
    indices = np.random.default_rng(PARTITION_SEED).integers(0, SPLITS, size=(12000, SPLITS))
    for number in range(1, rounds+1):
        factor = np.array([r["heldout_nll"] for r in by_case[number, "factor"]])
        balanced = np.array([r["heldout_nll"] for r in by_case[number, "balanced"]])
        for mode in modes:
            rows = by_case[number, mode]
            nll = np.array([r["heldout_nll"] for r in rows])
            differences = nll - balanced
            interval = np.quantile(differences[indices].mean(axis=1), [0.025, 0.975])
            distances = np.abs(nll-factor)
            distance_delta = distances - np.abs(balanced-factor)
            distance_interval = np.quantile(distance_delta[indices].mean(axis=1), [0.025, 0.975])
            append_csv(output / "summary.csv", [dict(
                round=number, variant=mode, paired_draws=SPLITS, mean_nll=float(nll.mean()),
                mean_delta_vs_factor=float((nll-factor).mean()), mean_delta_vs_balanced=float(differences.mean()),
                paired_bootstrap_lo=float(interval[0]), paired_bootstrap_hi=float(interval[1]),
                mean_abs_delta_vs_factor=float(distances.mean()),
                mean_abs_delta_change_vs_balanced=float(distance_delta.mean()),
                paired_abs_delta_bootstrap_lo=float(distance_interval[0]), paired_abs_delta_bootstrap_hi=float(distance_interval[1]),
                draws_closer_to_factor_than_balanced=int((distance_delta < 0).sum()),
                draws_better_than_balanced=int((differences < 0).sum()),
                draws_better_than_factor=int((nll < factor).sum()),
                within_original_bound=sum(r["within_original_bound"] for r in rows),
                max_frobenius_error=max(r["aggregate_frobenius_error"] for r in rows),
            )])


def restore_verified_prefix(command, args, root, reference, count, vk, agg_vk, bindings):
    source = args.source_chain / "aligned-chain"
    for number in range(1, count+1):
        directory = f"round-{number}"
        shutil.copytree(source / directory, root / directory, dirs_exist_ok=True)
    next_name = f"round-{count+1}/plan.json"
    shutil.copyfile(source / next_name, root / next_name)
    genesis = root / "round-1/plan.json"
    original = read_json(genesis)
    if any(original[key] != value for key, value in bindings.items()):
        raise RuntimeError("training initialization differs from the original authorized genesis")
    with (args.previous_results / "verified_rounds.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if [int(row["round"]) for row in rows] != list(range(1, count+1)) or any(int(r["seed"]) != AUDIT_SEED for r in rows):
        raise RuntimeError("published proof prefix has unexpected rounds or seed")
    previous = None
    for number, row in enumerate(rows, 1):
        directory = root / f"round-{number}"
        expected_terminals, expected_candidate, expected_nll, expected_squared = reference[number-1]
        if (last_round_terminal_adapters(directory) != expected_terminals or
                adapter_from_json(read_json(directory / "candidate.json")) != expected_candidate or
                int(row["raw_squared_residual"]) != expected_squared or abs(float(row["heldout_nll"]) - expected_nll) > 1e-12):
            raise RuntimeError("the restored proof prefix differs from the replicated training")
        next_plan = read_json(root / f"round-{number+1}/plan.json")
        previous = row["selected_adapter"], row["selected_state"]
        if (next_plan["initial_adapter"], next_plan["parent_state"]) != previous:
            raise RuntimeError("restored adapter or state is missing from the next plan")
    report, _, _ = command("verify-aggregation-chain", vk, agg_vk, genesis,
                            args.source_chain / "chain-schedule.json", THRESHOLD, root)
    if f"ACCEPT CHAIN {count} rounds, head round {count} state {previous[1]}" not in report:
        raise RuntimeError("original proof prefix did not pass an independent replay")
    append_csv(args.output / "verified_rounds.csv", [{**row, "proof_origin": "restored"} for row in rows])
    print(f"Seed {AUDIT_SEED}: independently replayed original rounds 1–{count}", flush=True)
    return previous, reference[count-1][1]


def audit_aligned(args, model, projection, base, train, heldout, reference, env, *, prefix_rounds=0, seed=AUDIT_SEED):
    rounds = len(reference)
    if prefix_rounds and seed != AUDIT_SEED:
        raise ValueError("the restored chain belongs to the original audit seed")
    if any(squared > THRESHOLD for _, _, _, squared in reference):
        append_csv(args.output / "chain_audit.csv", [dict(seed=seed, rounds=0, accepted=0,
                                                         result="preselected_seed_exceeds_fixed_bound")])
        print("Preselected seed exceeded the fixed aggregation bound", flush=True)
        return
    proof_env = {**env, "GOMAXPROCS": str(args.threads // args.proof_workers)}
    vk, agg_vk = args.local_keys / "vk.bin", args.agg_keys / "vk.bin"

    def command(name, *values):
        return profiled_child([str(args.tool), name, *map(str, values)], env)

    def prove(statement, witness, bundle):
        return profiled_child([str(args.tool), "prove-linked", str(args.local_keys), str(statement),
                               str(witness), str(bundle)], proof_env)

    base_path = args.work / "base.json"
    write_json(base_path, flatten(base))
    start = initial_adapter(seed)
    initial_path = args.work / "initial.json"
    write_json(initial_path, encoded(start))
    bindings = json.loads(command("projection-round-bindings", base_path, initial_path)[0])
    tag = f"tinystories-alignment-replication:{seed}:{sha256(args.output / 'data_windows.csv')}:{sha256(args.model / 'pytorch_model.bin')}"
    run = hashlib.sha256(tag.encode()).hexdigest()
    parent = hashlib.sha256(b"tinystories-alignment-replication-genesis").hexdigest()
    clients = [dict(client_id=client, dataset_root="", slot=0) for client in CLIENTS]
    common = dict(min_accepted=len(clients), local_steps=STEPS, clients=clients)
    root = args.work / "aligned-chain"
    for number in range(1, rounds+2):
        (root / f"round-{number}").mkdir(parents=True)
    genesis = root / "round-1/plan.json"
    previous = None
    if prefix_rounds:
        previous, start = restore_verified_prefix(command, args, root, reference, prefix_rounds, vk, agg_vk, bindings)
    else:
        write_json(genesis, dict(version="zkfedlora/decoder-round/v3", run_id=run, round=1, parent_state=parent,
                                **bindings, **common, proof_scope="projection"))
    schedules = [dict(version="zkfedlora/decoder-schedule/v3", round=n, **common) for n in range(2, rounds+2)]
    schedule = args.work / "schedule.json"
    chain = args.work / "chain-schedule.json"
    write_json(chain, dict(version="zkfedlora/decoder-chain/v3", rounds=schedules[:-1]))
    for number, (expected_terminals, expected_candidate, expected_nll, expected_squared) in enumerate(
        reference[prefix_rounds:], prefix_rounds+1,
    ):
        directory, successor = (root / f"round-{i}" for i in (number, number+1))
        private = args.work / "private" / f"round-{number}"
        plan = read_json(directory / "plan.json")
        if previous and (plan["initial_adapter"], plan["parent_state"]) != previous:
            raise RuntimeError("approved adapter was not committed into the next plan")
        terminals = train_round(command, prove, args.proof_workers, model, projection, base, start, train,
                                plan, directory, private, args.output, "aligned")
        if terminals != expected_terminals:
            raise RuntimeError("certified client terminal adapters differ from the precomputed experiment")
        write_json(schedule, schedules[number-1])

        def candidate_builder(target, weights, rank):
            if target != weight_sum(terminals) or weights != WEIGHTS or rank != RANK:
                raise RuntimeError("mismatched aggregation inputs")
            return encoded(aggregate("aligned", terminals)[0])

        start, row = finalize_round(command, args.local_keys, args.agg_keys, base_path, directory, private, schedule,
                                    successor / "plan.json", terminals, "gram", candidate_builder=candidate_builder)
        nll = float(evaluate(model, projection, start, heldout).mean())
        if start != expected_candidate or abs(nll - expected_nll) > 1e-12 or row["raw_squared_residual"] != expected_squared:
            raise RuntimeError("proved candidate does not reproduce the paired experiment")
        previous = row["selected_adapter"], row["selected_state"]
        record = {**row, "branch": "aligned", "seed": seed, "heldout_nll": nll}
        if prefix_rounds:
            record["proof_origin"] = "generated"
        append_csv(args.output / "verified_rounds.csv", [record])
        print(f"Seed {seed} round {number}: verified aggregation and committed next adapter", flush=True)

    report, elapsed, _ = command("verify-aggregation-chain", vk, agg_vk, genesis, chain, THRESHOLD, root)
    if f"ACCEPT CHAIN {rounds} rounds, head round {rounds} state {previous[1]}" not in report:
        raise RuntimeError("independent chain audit failed")
    append_csv(args.output / "chain_audit.csv", [dict(seed=seed, rounds=rounds, accepted=1, result="verified",
                                                     head_state=previous[1], audit_ms=elapsed)])
    last = root / f"round-{rounds}"
    replay = root / f"round-{rounds-1}" / "aggregation-proof.bin"
    verify_failure([str(args.tool), "verify-aggregation-error", str(agg_vk), str(last / "result.json"),
                    str(last / "aggregation-plan.json"), str(last / "candidate.json"), str(replay)],
                   env, "invalid aggregation error proof")
    append_csv(args.output / "negative_checks.csv", [dict(case="previous_round_certificate_replayed", rejected=1)])


def main(args):
    if not 1 <= args.proof_workers <= args.threads:
        raise ValueError("expected at least one thread per proof worker")
    args.work.mkdir()
    args.output.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads), "ZKFED_ROUND_VERIFY_WORKERS": "2",
           "ZKFED_ROUND_REUSE_PARAMETERS": "1"}
    model, tokenizer, projection, versions = load_training_projection(args.model, args.threads)
    base = matrix(quantize(projection.layer.weight.T, CONFIG.scale), WIDTH)
    draws, heldout = data_partitions(args.dataset, tokenizer, args.output)
    write_json(args.output / "environment.json", dict(
        model="roneneldan/TinyStories-1M", model_revision=MODEL_REVISION, checkpoint_sha256=sha256(args.model / "pytorch_model.bin"),
        dataset="roneneldan/TinyStories", data_revision=DATA_REVISION, dataset_sha256=sha256(args.dataset),
        tokenizer_sha256=sha256(args.model / "tokenizer.json"), layer=LAYER, width=WIDTH, rank=RANK,
        positions=POSITIONS, clients=CLIENTS, local_steps=STEPS, rounds=ROUNDS, heldout_windows=HELDOUT,
        training_draws=SPLITS, partition_seed=PARTITION_SEED, initial_seeds=INITIAL_SEEDS, audit_seed=AUDIT_SEED,
        bootstrap="12000 paired resamples across draws, conditional on one shared held-out set",
        gram_policy="unit weights, absolute Frobenius tolerance 0.002",
        aggregation_schedule="orthogonal and aligned transforms applied at every round, with factor mean A from that branch",
        learning_rate_q=CONFIG.learning_rate_q, max_squared_residual=THRESHOLD, gomaxprocs=args.threads,
        proof_workers=args.proof_workers, executable_sha256=sha256(args.tool),
        local_vk_sha256=sha256(args.local_keys / "vk.bin"), gram_vk_sha256=sha256(args.agg_keys / "vk.bin"),
        numpy=np.__version__, **versions,
    ))
    rows, audited = [], None
    for seed, train in draws.items():
        points, reference = experiment(model, projection, base, seed, train, heldout, args.output)
        rows.extend(points)
        if seed == AUDIT_SEED:
            audited = reference
    summarize(rows, args.output)
    audit_aligned(args, model, projection, base, draws[AUDIT_SEED], heldout, audited, env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("tool", "local-keys", "agg-keys", "model", "dataset", "work", "output"):
        parser.add_argument(f"--{flag}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--proof-workers", type=int, default=2)
    main(parser.parse_args())
