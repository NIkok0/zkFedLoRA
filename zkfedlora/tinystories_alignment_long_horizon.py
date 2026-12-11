"""Extend the paired TinyStories alignment experiment and its audited chain."""

import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from .aggregation_error_bench import CONFIG
from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .decoder_smoke import matrix
from .phase5_bench import append_csv
from .tinystories_aggregation_loop import CLIENTS, HELDOUT, STEPS, THRESHOLD, WIDTH
from .tinystories_alignment_replication import AUDIT_SEED, INITIAL_SEEDS, ROUNDS as PREFIX_ROUNDS, audit_aligned, experiment, summarize
from .tinystories_federated_bench import read_json
from .tinystories_projection_bench import POSITIONS, load_training_projection, quantize


ROUNDS = 8
MODES = ("factor", "balanced", "aligned")
EXTENSION_SEED = 84302026


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def digest_window(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def extend_partitions(dataset, tokenizer, previous, output):
    old = csv_rows(previous / "data_windows.csv")
    stories = dataset.read_text(encoding="utf-8").split("<|endoftext|>")

    def tokens(row):
        return tuple(tokenizer.encode(stories[row].strip(), add_special_tokens=False)[:POSITIONS+1])

    occupied, seen = set(), set()
    partition, heldout = defaultdict(dict), {}
    for record in old:
        row, slot = int(record["dataset_row"]), int(record["slot"])
        ids = tokens(row)
        if row in occupied or ids in seen or len(ids) != POSITIONS+1 or digest_window(ids) != record["window_sha256"]:
            raise RuntimeError("the prior training or held-out windows could not be restored exactly")
        occupied.add(row)
        seen.add(ids)
        if record["split"] == "heldout":
            heldout[slot] = ids
        else:
            partition[int(record["seed"]), int(record["client"])][slot] = ids
    if (set(heldout) != set(range(HELDOUT)) or set(partition) != {(seed, client) for seed in INITIAL_SEEDS for client in CLIENTS}
            or any(set(slots) != set(range(PREFIX_ROUNDS*STEPS)) for slots in partition.values())):
        raise RuntimeError("the previous data manifest has unexpected client schedules")

    new = []
    rng = np.random.default_rng(EXTENSION_SEED)
    add = (ROUNDS-PREFIX_ROUNDS)*STEPS
    required = len(INITIAL_SEEDS)*add
    for i, client in enumerate(CLIENTS):
        pool = []
        for block in (250*i, 2000+250*i):
            for row in range(block, min(block+250, len(stories))):
                if row in occupied:
                    continue
                ids = tokens(row)
                if len(ids) == POSITIONS+1 and ids not in seen:
                    pool.append((row, ids))
                    seen.add(ids)
            if len(pool) >= required:
                break
        if len(pool) < required:
            raise RuntimeError(f"client {client} has fewer than {required} unique extension windows")
        picks = rng.choice(len(pool), required, replace=False)
        for j, seed in enumerate(INITIAL_SEEDS):
            slots = partition[seed, client]
            for index in picks[j*add:(j+1)*add]:
                row, ids = pool[index]
                slot = len(slots)
                slots[slot] = ids
                new.append(dict(split="train", seed=seed, client=client, slot=slot, dataset_row=row,
                                window_sha256=digest_window(ids)))
    append_csv(output / "data_windows.csv", old + new)
    draws = {seed: {client: [partition[seed, client][slot] for slot in range(ROUNDS*STEPS)]
                    for client in CLIENTS} for seed in INITIAL_SEEDS}
    return draws, [heldout[i] for i in range(HELDOUT)]


def verify_numeric_prefix(previous, rows):
    original = {(int(row["seed"]), int(row["round"]), row["variant"]): row for row in csv_rows(previous / "per_split.csv")}
    checked = 0
    for row in rows:
        if row["round"] > PREFIX_ROUNDS:
            continue
        expected = original[row["seed"], row["round"], row["variant"]]
        if (int(expected["integer_squared_residual"]) != row["integer_squared_residual"] or
                abs(float(expected["heldout_nll"])-row["heldout_nll"]) > 1e-12 or
                abs(float(expected["initial_nll"])-row["initial_nll"]) > 1e-12):
            raise RuntimeError("a three-round baseline no longer reproduces")
        checked += 1
    if checked != PREFIX_ROUNDS*len(INITIAL_SEEDS)*len(MODES):
        raise RuntimeError("missing numerical prefix")
    return checked


def late_round_stability(rows, output):
    losses = {(r["seed"], r["round"], r["variant"]): r["heldout_nll"] for r in rows}
    for seed in INITIAL_SEEDS:
        values = {mode: [abs(losses[seed, number, mode] - losses[seed, number, "factor"])
                         for number in range(PREFIX_ROUNDS+1, ROUNDS+1)] for mode in ("balanced", "aligned")}
        balanced, aligned = values["balanced"], values["aligned"]
        append_csv(output / "per_seed_stability.csv", [dict(
            seed=seed, late_rounds=len(aligned), late_rounds_closer_to_factor=sum(a < b for a, b in zip(aligned, balanced)),
            aligned_late_mean_abs_gap=float(np.mean(aligned)), balanced_late_mean_abs_gap=float(np.mean(balanced)),
            aligned_late_max_abs_gap=max(aligned), balanced_late_max_abs_gap=max(balanced),
            aligned_final_abs_gap=aligned[-1], balanced_final_abs_gap=balanced[-1],
        )])


def prove_saved_draw(args, model, projection, base, draws, heldout, env):
    saved = args.numeric_results
    metadata = read_json(saved / "environment.json")
    if (metadata["rounds"] != ROUNDS or metadata["extension_seed"] != EXTENSION_SEED or
            metadata["max_squared_residual"] != THRESHOLD or
            sha256(args.output / "data_windows.csv") != sha256(saved / "data_windows.csv")):
        raise RuntimeError("saved numerical results use a different experiment schedule or error bound")
    seed, prefix = metadata["audit_seed"], metadata["reused_proof_rounds"]
    points, reference = experiment(model, projection, base, seed, draws[seed], heldout,
                                   args.output, rounds=ROUNDS, modes=("aligned",))
    expected = {int(row["round"]): row for row in csv_rows(saved / "per_split.csv")
                if int(row["seed"]) == seed and row["variant"] == "aligned"}
    if len(expected) != ROUNDS or any(
        int(expected[row["round"]]["integer_squared_residual"]) != row["integer_squared_residual"] or
        abs(float(expected[row["round"]]["heldout_nll"])-row["heldout_nll"]) > 1e-12
        for row in points
    ):
        raise RuntimeError("saved numerical checkpoints could not be reproduced")
    audit_aligned(args, model, projection, base, draws[seed], heldout, reference, env, prefix_rounds=prefix, seed=seed)


def main(args):
    if not 1 <= args.proof_workers <= args.threads:
        raise ValueError("expected at least one thread per proof worker")
    args.work.mkdir()
    args.output.mkdir()
    previous = read_json(args.previous_results / "environment.json")
    inputs = {"checkpoint_sha256": args.model / "pytorch_model.bin", "dataset_sha256": args.dataset,
              "tokenizer_sha256": args.model / "tokenizer.json", "local_vk_sha256": args.local_keys / "vk.bin",
              "gram_vk_sha256": args.agg_keys / "vk.bin"}
    for key, path in inputs.items():
        if sha256(path) != previous[key]:
            raise RuntimeError(f"experiment input differs from the original run: {key}")
    env = {**os.environ, "GOMAXPROCS": str(args.threads), "ZKFED_ROUND_VERIFY_WORKERS": "2",
           "ZKFED_ROUND_REUSE_PARAMETERS": "1"}
    model, tokenizer, projection, versions = load_training_projection(args.model, args.threads)
    base = matrix(quantize(projection.layer.weight.T, CONFIG.scale), WIDTH)
    draws, heldout = extend_partitions(args.dataset, tokenizer, args.previous_results, args.output)
    if args.numeric_results:
        prove_saved_draw(args, model, projection, base, draws, heldout, env)
        return
    results, by_seed = [], {}
    for seed, train in draws.items():
        points, reference = experiment(model, projection, base, seed, train, heldout, args.output, rounds=ROUNDS, modes=MODES)
        results.extend(points)
        by_seed[seed] = reference
    prefix_cases = verify_numeric_prefix(args.previous_results, results)
    summarize(results, args.output, rounds=ROUNDS, modes=MODES)
    late_round_stability(results, args.output)

    eligible = [seed for seed, trace in by_seed.items() if all(squared <= THRESHOLD for _, _, _, squared in trace)]
    seed = min(eligible, default=AUDIT_SEED)
    reused = PREFIX_ROUNDS if seed == AUDIT_SEED and eligible else 0
    write_json(args.output / "environment.json", {
        **previous, **versions, "rounds": ROUNDS, "modes": MODES, "extension_seed": EXTENSION_SEED,
        "audit_seed": seed, "original_audit_seed": AUDIT_SEED, "reused_proof_rounds": reused,
        "audit_selection": "first original seed satisfying the fixed Q16 residual bound in every round",
        "prefix_cases_reproduced": prefix_cases, "prefix_manifest_sha256": sha256(args.previous_results / "data_windows.csv"),
        "extension_sampling": "sample unused rows in each original client block, with a disjoint reserve block if needed",
        "aggregation_schedule": "nonorthogonal alignment every round against that branch's client factor mean A",
        "gomaxprocs": args.threads, "proof_workers": args.proof_workers, "executable_sha256": sha256(args.tool),
    })
    audit_aligned(args, model, projection, base, draws[seed], heldout, by_seed[seed], env, prefix_rounds=reused, seed=seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("tool", "local-keys", "agg-keys", "model", "dataset", "work", "output", "source-chain", "previous-results"):
        parser.add_argument(f"--{flag}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--numeric-results", type=lambda path: Path(path).resolve(),
                        help="regenerate proofs for a completed numerical run in fresh work and output directories")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--proof-workers", type=int, default=2)
    main(parser.parse_args())
