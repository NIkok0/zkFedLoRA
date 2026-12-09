"""Reproduce the matrix and end-to-end decoder LoRA rank ablations."""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .decoder_smoke import altered_gradient
from .phase5_bench import (
    DECODER_VERIFICATION, VARIANTS, append_csv, matrix_case, profiled_child, summarize_matrix,
)
from .resident_bench import memory
from .resident_longrun import read_stages
from .resident_prover import DecoderProverRejected, resident_decoder_prover


MATRIX_SHAPES = ((2, 4, 1), (2, 4, 2), (8, 32, 1), (8, 32, 2), (8, 32, 4), (8, 32, 8))
CONSTRAINTS = re.compile(r"^Decoder rank=(\d+) constraints=(\d+)\s*$", re.MULTILINE)


def benchmark_matrix(args: argparse.Namespace, env: dict[str, str]) -> dict[tuple[int, str], int]:
    layouts = {}
    for i, shape in enumerate(MATRIX_SHAPES):
        digests = set()
        order = VARIANTS[i % len(VARIANTS):] + VARIANTS[:i % len(VARIANTS)]
        for variant in order:
            rows = matrix_case(args.matrixbench.resolve(), shape, variant, args.samples, env)
            digests.update(row["output_digest"] for row in rows)
            median = summarize_matrix(rows)
            append_csv(args.output / "matrix_trials.csv", rows)
            append_csv(args.output / "matrix_medians.csv", [median])
            if shape[:2] == (2, 4):
                layouts[(shape[2], variant)] = median["proof_bytes"]
        if len(digests) != 1:
            raise RuntimeError(f"the matrix variants disagree on outputs for shape {shape}")
        print(f"Verified matrix variants at n={shape[0]}, d={shape[1]}, rank={shape[2]}", flush=True)
    return layouts


def verify_failure(cmd: list[str], env: dict[str, str], diagnostic: str) -> None:
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
    if result.returncode == 0 or diagnostic not in result.stderr:
        raise RuntimeError(f"expected {diagnostic!r}, got exit {result.returncode}\n{result.stderr}")


def benchmark_decoder(args: argparse.Namespace, work: Path, env: dict[str, str], layouts: dict) -> None:
    configs = {
        1: (args.rank1.resolve(), args.keys1.resolve()),
        2: (args.rank2.resolve(), args.keys2.resolve()),
    }
    inputs, public, counts = {}, {}, {}
    expected_statements = {}
    checks = work / "checks"
    checks.mkdir()
    for rank, (executable, keys) in configs.items():
        fixture, verifier = work / f"fixture-{rank}", work / f"verifier-{rank}"
        stdout, _, _ = profiled_child([str(executable), "decoder-constraints", str(keys)], env)
        match = CONSTRAINTS.search(stdout)
        if match is None or int(match[1]) != rank or int(match[2]) <= 0:
            raise RuntimeError(f"missing circuit metadata for rank {rank}")
        counts[rank] = int(match[2])
        profiled_child([str(executable), "decoder-fixture", str(fixture)], env)
        witness = json.loads((fixture / "witness.json").read_text(encoding="utf-8"))
        if len(witness["a"]) != 4 * rank or len(witness["b"]) != 3 * rank:
            raise RuntimeError(f"fixture adapter disagrees with rank {rank}")
        verifier.mkdir()
        for source in (keys / "vk.bin", fixture / "plan.bin", fixture / "statement.bin"):
            shutil.copy2(source, verifier)
        inputs[rank] = tuple(fixture / name for name in ("statement.bin", "witness.json", "membership.json"))
        public[rank] = tuple(str(verifier / name) for name in ("vk.bin", "plan.bin", "statement.bin"))

    for variant in VARIANTS:
        measured = {**env, "ZKFED_DECODER_MATRIX": variant, "ZKFED_PROFILE_DECODER": "1"}
        for rank, (executable, keys) in configs.items():
            start = perf_counter()
            rows = []
            with resident_decoder_prover(executable, keys, env=measured) as worker:
                startup_ms = (perf_counter() - start) * 1000
                rss_ready, _ = memory(worker.pid)
                for trial in range(args.samples + 1):
                    bundle = work / f"rank-{rank}-{variant}-{trial}.bin"
                    offset = os.fstat(worker.log.fileno()).st_size
                    start = perf_counter()
                    worker.prove(*inputs[rank], bundle)
                    elapsed = (perf_counter() - start) * 1000
                    rss, peak = memory(worker.pid)
                    stages = read_stages(worker, offset, elapsed)
                    verify = [str(executable), "verify-decoder", *public[rank], str(bundle)]
                    answer, verify_ms, _ = profiled_child(verify, measured)
                    match = DECODER_VERIFICATION.search(answer)
                    if (match is None or int(match[2]) != layouts[(rank, variant)]
                            or int(match[4]) != bundle.stat().st_size):
                        raise RuntimeError(f"unexpected bundle layout for rank {rank} {variant}")
                    if expected_statements.setdefault(rank, match[1]) != match[1]:
                        raise RuntimeError(f"variant changed the training statement for rank {rank}")
                    if trial:
                        rows.append(dict(rank=rank, variant=variant, trial=trial, constraints=counts[rank],
                                         request_ms=elapsed, verify_ms=verify_ms, rss_kib=rss, worker_peak_rss_kib=peak,
                                         matrix_bytes=int(match[2]), arithmetic_bytes=int(match[3]),
                                         bundle_bytes=int(match[4]), **stages))
                        append_csv(args.output / "decoder_trials.csv", rows[-1:])
                    elif variant == "dense-per-point":
                        verify_failure(verify, {**measured, "ZKFED_DECODER_MATRIX": "low-rank-batched"},
                                       "invalid LoRA matrix proof")
                if rank == 2 and variant == "low-rank-batched":
                    foreign_vk = public[1][0]
                    verify_failure([str(executable), "verify-decoder", foreign_vk, *public[rank][1:], str(bundle)],
                                   measured, "invalid decoder training proof")
                    verify_failure([str(configs[1][0]), "verify-decoder", *public[rank], str(bundle)],
                                   measured, "different arithmetic configuration")
                    statement, witness, membership = inputs[rank]
                    forged, changed = altered_gradient(statement.read_bytes(), json.loads(witness.read_text()))
                    bad_statement, bad_witness, rejected = (checks / name for name in
                                                            ("statement.bin", "witness.json", "rejected.bin"))
                    bad_statement.write_bytes(forged)
                    bad_witness.write_text(json.dumps(changed), encoding="utf-8")
                    try:
                        worker.prove(bad_statement, bad_witness, membership, rejected)
                    except DecoderProverRejected as error:
                        if "constraint" not in str(error) or rejected.exists():
                            raise RuntimeError("expected a decoder constraint failure without a bundle") from error
                    else:
                        raise RuntimeError("rank-two decoder accepted an inconsistent loss gradient")
                    print("Rejected mismatched rank, verification key, and inconsistent loss gradient", flush=True)
            fields = ("request_ms", "verify_ms", "rss_kib", "worker_peak_rss_kib", "matrix_bytes",
                      "arithmetic_bytes", "bundle_bytes", *stages)
            append_csv(args.output / "decoder_medians.csv", [{
                "rank": rank, "variant": variant, "samples": len(rows), "constraints": counts[rank],
                "startup_ms": startup_ms, "rss_ready_kib": rss_ready,
                **{field: statistics.median(row[field] for row in rows) for field in fields},
            }])
            print(f"Verified decoder rank {rank}, {variant}, {len(rows)} measured requests", flush=True)


def main(args: argparse.Namespace) -> None:
    if platform.system() != "Linux":
        raise RuntimeError("RSS measurements require Linux")
    if not 1 <= args.samples <= 20 or args.threads < 1:
        raise ValueError("expected 1–20 measured requests and a positive thread count")
    args.output.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads)}
    for name in ("ZKFED_PROFILE_DECODER", "ZKFED_PROFILE_RSS", "ZKFED_DECODER_MATRIX"):
        env.pop(name, None)
    paths = {"matrixbench": args.matrixbench, "rank1": args.rank1, "rank2": args.rank2,
             **{f"rank{rank}_{name}": keys / f"{name}.bin"
                for rank, keys in ((1, args.keys1), (2, args.keys2)) for name in ("circuit", "pk", "vk")}}
    hashes = {}
    for name, path in paths.items():
        with path.open("rb") as file:
            hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    metadata = {
        "kernel": platform.release(), "machine": platform.machine(), "cpu": cpu,
        "available_logical_cpus": len(os.sched_getaffinity(0)), "gomaxprocs": args.threads,
        "samples": args.samples, "warmups_per_configuration": 1, "sha256": hashes,
    }
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    layouts = benchmark_matrix(args, env)
    with TemporaryDirectory(prefix="zkfed-decoder-rank-") as directory:
        benchmark_decoder(args, Path(directory), env, layouts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rank1", "rank2", "keys1", "keys2", "matrixbench", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
