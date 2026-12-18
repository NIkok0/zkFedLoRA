"""Measure the Dense–Gram crossover at TinyStories-1M's projection width."""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import statistics
from pathlib import Path

import numpy as np

from .aggregation_error_bench import CONFIG, MODES, TOLERANCE_DENOMINATOR, candidate_for, gram_squared
from .decoder_bridge_bench import key_domain_cardinality
from .decoder_rank_bench import verify_failure
from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .decoder_smoke import flatten, matrix
from .layer import Adapter
from .phase5_bench import append_csv, profiled_child, reported_rss
from .tinystories_federated_bench import read_json
from .tinystories_projection_bench import WIDTH


RANKS = (2, 4, 8)
CLIENTS = (2, 4, 8)
ANCHOR = (2, 4)
SEED = 20261211
CONSTRAINTS = re.compile(r"^AGGREGATION CONSTRAINTS width=(\d+)x(\d+) rank=(\d+) clients=(\d+) mode=(\S+) count=(\d+)$",
                         re.MULTILINE)
RESIDENT = re.compile(r"^AGGREGATION RESIDENT trial=(\d+) ms=([\d.]+) peak_kib=(\d+)$", re.MULTILINE)
STARTUP = re.compile(r"^AGGREGATION RESIDENT STARTUP ms=([\d.]+)$", re.MULTILINE)


def command(tool, env, name, *args):
    return profiled_child([str(tool), name, *map(str, args)], env)


def constraint_grid(tools, env, output):
    pairs = sorted([(n, rank) for n in CLIENTS for rank in RANKS] + [(6, 8), (7, 8)])
    counts = {}
    for n, rank in pairs:
        values = {}
        for mode in MODES:
            text, _, _ = command(tools[rank], env, "profile-aggregation-constraints", mode, n)
            match = CONSTRAINTS.search(text)
            if match is None or tuple(map(int, match.groups()[:4])) != (WIDTH, WIDTH, rank, n) or match[5] != mode:
                raise RuntimeError(f"unexpected constraint profile at {n=}, {rank=}, {mode=}")
            values[mode] = int(match[6])
        dense, gram = values["dense"], values["low-rank"]
        counts[n, rank] = values
        append_csv(output / "constraints.csv", [dict(
            clients=n, rank=rank, residual_inner=(n + 1) * rank, dense_constraints=dense,
            gram_constraints=gram, gram_savings_pct=round(100 * (dense - gram) / dense, 6),
        )])
        print(f"{n} clients, rank {rank}: Dense {dense}, Gram {gram}", flush=True)
    return counts


def make_synthetic_clients(tool, env, case, n, rank):
    rng = np.random.default_rng(SEED)
    base = case / "base.json"
    write_json(base, [0] * (WIDTH * WIDTH))
    shapes = {"a": (rank, WIDTH), "b": (WIDTH, rank)}
    shared = {name: rng.integers(-4096, 4097, size=shape) for name, shape in shapes.items()}
    clients, accepted = [], []
    for client in range(1, n + 1):
        adapter = {name: (shared[name] + rng.integers(-96, 97, size=shape)).ravel().tolist()
                   for name, shape in shapes.items()}
        path = case / f"synthetic-client-{client}.json"
        write_json(path, adapter)
        info, _, _ = command(tool, env, "projection-round-bindings", base, path)
        accepted.append(dict(client_id=client, adapter_digest=json.loads(info)["initial_adapter"]))
        clients.append(adapter)
    receipt = case / "synthetic-receipt.json"
    state = hashlib.sha256(f"zkfedlora/synthetic-aggregation-scaling/{SEED}/{n}/{rank}".encode()).hexdigest()
    write_json(receipt, dict(state_digest=state, accepted=accepted))
    return receipt, clients


def prepare_case(tool, env, args, case, n, rank):
    case.mkdir()
    if (n, rank) == ANCHOR:
        source = args.source
        report, _, _ = command(tool, env, "audit-decoder-store", args.source_key, source / "genesis.json",
                               source / "chain-schedule.json", source / "store")
        if "ACCEPT STORE 2 rounds" not in report:
            raise RuntimeError("TinyStories anchor did not pass the source audit")
        snapshots = list((source / "store" / "snapshots").iterdir())
        snapshot, = [p for p in snapshots if read_json(p / "result.json")["round"] == 2]
        receipt = snapshot / "result.json"
        clients = [read_json(snapshot / "submissions" / f"client-{entry['client_id']}" / "step-1" / "adapter.json")
                   for entry in read_json(receipt)["accepted"]]
        source_kind = "audited_tinystories_round_2"
    else:
        receipt, clients = make_synthetic_clients(tool, env, case, n, rank)
        source_kind = "synthetic_q16"
    if len(clients) != n:
        raise RuntimeError("unexpected aggregation client count")
    weights = (1,) * n
    adapters = [Adapter(matrix(client["a"], WIDTH), matrix(client["b"], rank)) for client in clients]
    target = adapters[0].b.matmul(adapters[0].a)
    for adapter in adapters[1:]:
        target = target.add(adapter.b.matmul(adapter.a))
    candidate_raw = candidate_for(target, weights, rank)
    candidate = Adapter(matrix(candidate_raw["a"], WIDTH), matrix(candidate_raw["b"], rank))
    residual = target.add(candidate.b.matmul(candidate.a).map(lambda value: -n * value))
    squared = sum(value**2 for value in flatten(residual))
    denominator = n * CONFIG.scale**2
    threshold = denominator**2 // TOLERANCE_DENOMINATOR**2
    if not 0 < squared <= threshold or squared != gram_squared(adapters, candidate, weights):
        raise RuntimeError("Dense and Gram references disagreed or exceeded the common tolerance")
    candidate_path, witness, plan, below = (case / name for name in ("candidate.json", "witness.json", "plan.json", "below.json"))
    write_json(candidate_path, candidate_raw)
    write_json(witness, dict(clients=clients, candidate=candidate_raw))
    command(tool, env, "plan-aggregation-error", receipt, candidate_path, *weights, threshold, plan)
    command(tool, env, "plan-aggregation-error", receipt, candidate_path, *weights, squared - 1, below)
    append_csv(args.output / "fixtures.csv", [dict(
        clients=n, rank=rank, source=source_kind, dense_squared=squared, gram_squared=squared,
        threshold=threshold, frobenius_error=math.sqrt(squared) / denominator,
        plan_sha256=sha256(plan), witness_sha256=sha256(witness), candidate_sha256=sha256(candidate_path),
    )])
    return receipt, candidate_path, witness, plan, below


def measure_case(tool, env, args, n, rank, counts, index):
    case = args.work / f"clients{n}-rank{rank}"
    receipt, candidate, witness, plan, below = prepare_case(tool, env, args, case, n, rank)
    state = read_json(receipt)["state_digest"]
    keys = {}
    for mode in MODES:
        if (n, rank) == ANCHOR and args.anchor_keys:
            keys[mode] = args.anchor_keys / mode
        else:
            keys[mode] = case / f"{mode}-keys"
            command(tool, env, "setup-aggregation-error", keys[mode], mode, n)
        text, _, _ = command(tool, env, "decoder-constraints", keys[mode])
        if f"constraints={counts[mode]} " not in f"{text.strip()} ":
            raise RuntimeError("proof keys disagreed with the constraint sweep")

    def verify(mode, selected_plan, proof):
        return [str(tool), "verify-aggregation-error", str(keys[mode] / "vk.bin"),
                str(receipt), str(selected_plan), str(candidate), str(proof)]

    samples = []

    def record(mode, process, trial, prove_ms, peak, proof):
        report, verify_ms, _ = profiled_child(verify(mode, plan, proof), env)
        if f"ACCEPT AGGREGATION ERROR {state} " not in report:
            raise RuntimeError("independent verification did not accept the measured proof")
        if trial:
            row = dict(clients=n, rank=rank, mode=mode, process=process, trial=trial,
                       prove_ms=prove_ms, verify_ms=verify_ms, peak_rss_kib=peak, proof_bytes=proof.stat().st_size)
            samples.append(row)
            append_csv(args.output / "proof_trials.csv", [row])

    modes = MODES if index % 2 == 0 else MODES[::-1]
    for trial in range(args.samples + 1):
        for mode in modes if trial % 2 == 0 else modes[::-1]:
            proof = case / f"fresh-{mode}-{trial}.bin"
            _, elapsed, log = command(tool, {**env, "ZKFED_PROFILE_RSS": "1"}, "prove-aggregation-error",
                                      keys[mode], plan, witness, proof)
            record(mode, "fresh", trial, elapsed, reported_rss(log), proof)

    for mode in modes[::-1]:
        resident = case / f"resident-{mode}"
        text, _, _ = command(tool, env, "bench-resident-aggregation-error", keys[mode], plan, witness, resident, args.samples)
        trials = RESIDENT.findall(text)
        startup = STARTUP.search(text)
        if [int(trial) for trial, _, _ in trials] != list(range(args.samples + 1)) or not startup:
            raise RuntimeError("missing resident samples or key load time")
        for trial, elapsed, peak in trials:
            record(mode, "resident", int(trial), float(elapsed), int(peak), resident / f"proof-{trial}.bin")
        append_csv(args.output / "key_profiles.csv", [dict(
            clients=n, rank=rank, mode=mode, fft_domain=key_domain_cardinality(keys[mode] / "pk.bin"),
            resident_key_load_ms=float(startup[1]), proving_key_bytes=(keys[mode] / "pk.bin").stat().st_size,
            verifying_key_sha256=sha256(keys[mode] / "vk.bin"),
        )])
        proof = case / f"fresh-{mode}-1.bin"
        other = next(name for name in MODES if name != mode)
        verify_failure(verify(mode, below, proof), env, "invalid aggregation error proof")
        verify_failure(verify(other, plan, proof), env, "invalid aggregation error proof")
        append_csv(args.output / "negative_checks.csv", [
            dict(clients=n, rank=rank, mode=mode, test=test, rejected=1)
            for test in ("changed_threshold", "different_circuit_key")
        ])

    for mode in MODES:
        for process in ("fresh", "resident"):
            group = [row for row in samples if (row["mode"], row["process"]) == (mode, process)]
            append_csv(args.output / "proof_medians.csv", [
                dict(clients=n, rank=rank, mode=mode, process=process, samples=len(group), **{
                    metric: statistics.median(row[metric] for row in group)
                    for metric in ("prove_ms", "verify_ms", "peak_rss_kib", "proof_bytes")
                })
            ])
    print(f"Verified all fresh and resident proofs at {n} clients, rank {rank}", flush=True)


def main(args):
    if args.threads < 1 or not 1 <= args.samples <= 20:
        raise ValueError("expected a positive thread count and 1–20 samples")
    args.output.mkdir()
    args.work.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads), "OPENBLAS_NUM_THREADS": "1"}
    env.pop("ZKFED_PROFILE_RSS", None)
    tools = {rank: (args.binaries / f"rank{rank}").resolve() for rank in RANKS}
    counts = constraint_grid(tools, env, args.output)
    relative_gap = {shape: (modes["low-rank"] - modes["dense"]) / modes["dense"] for shape, modes in counts.items()}
    near = min((shape for shape in counts if shape != ANCHOR), key=lambda shape: abs(relative_gap[shape]))
    dense_win = max(relative_gap, key=relative_gap.get)
    cases = list(dict.fromkeys((ANCHOR, near, dense_win)))
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    metadata = dict(width=WIDTH, cpu=cpu, machine=platform.machine(), kernel=platform.release(),
                    logical_cpus=len(os.sched_getaffinity(0)), gomaxprocs=args.threads,
                    numpy=np.__version__, samples_per_process=args.samples, warmups_per_process=1,
                    timed_cases=cases, synthetic_seed=SEED, frobenius_tolerance=1 / TOLERANCE_DENOMINATOR,
                    synthetic_fixture="shared integer factors with independent perturbations; synthetic receipts are not training attestations",
                    resident_metric="wall time per request after loading keys, including input decoding and proof serialization",
                    memory_metric="process RSS high-water mark, cumulative within a resident session",
                    source_genesis_sha256=sha256(args.source / "genesis.json"), source_vk_sha256=sha256(args.source_key),
                    binary_sha256={rank: sha256(tool) for rank, tool in tools.items()})
    write_json(args.output / "environment.json", metadata)
    for index, (n, rank) in enumerate(cases):
        measure_case(tools[rank], env, args, n, rank, counts[n, rank], index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("binaries", "work", "output", "source", "source-key"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--anchor-keys", type=Path)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
