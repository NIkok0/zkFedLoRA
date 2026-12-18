"""Reproduce the Phase 5 CPU matrix sweep and fixed-size decoder measurements."""

import argparse
import csv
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


VARIANTS = ("dense-per-point", "low-rank-per-point", "low-rank-batched")
SHAPES = ((8, 32, 2), (4, 32, 2), (16, 32, 2), (8, 16, 2), (8, 64, 2),
          (8, 32, 1), (8, 32, 4), (8, 32, 8))
TIME_FIELDS = ("witness_ms", "commit_ms", "prove_relations_ms", "prove_openings_ms",
               "prove_ms", "verify_relations_ms", "verify_openings_ms", "verify_ms")
BYTE_FIELDS = ("relation_bytes", "opening_bytes", "statement_bytes")
DECODER_VERIFICATION = re.compile(
    r"ACCEPT DECODER ([0-9a-f]{64}) \(matrix=(\d+) bytes, arithmetic=(\d+) bytes, bundle=(\d+) bytes\)"
)
DECODER_STAGE_FIELDS = (
    "decoder_witness_and_parameters_ms", "matrix_proof_ms", "bridge_and_decoder_assignment_ms",
    "groth16_witness_ms", "circuit_load_ms", "proving_key_load_ms", "groth16_prove_ms", "bundle_write_ms",
)


def profiled_child(arguments: list[str], env: dict[str, str]) -> tuple[str, float, str]:
    start = perf_counter()
    child = subprocess.run(arguments, env=env, text=True, capture_output=True, timeout=600)
    elapsed = (perf_counter() - start) * 1000
    if child.returncode:
        raise RuntimeError(f"{arguments[0]} exited {child.returncode}\n{child.stdout}\n{child.stderr}")
    return child.stdout, elapsed, child.stderr


def reported_rss(stderr: str) -> int:
    match = re.search(r"^ZKFED_PEAK_RSS_KIB=([1-9]\d*)$", stderr, re.MULTILINE)
    if match is None:
        raise RuntimeError("decoder command did not report an executable peak RSS")
    return int(match[1])


def append_csv(path: Path, rows: list[dict]) -> None:
    first = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        if first:
            writer.writeheader()
        writer.writerows(rows)


def matrix_case(executable: Path, shape: tuple[int, int, int], variant: str, repeats: int,
                env: dict[str, str], *, opening_profile: bool = False) -> list[dict]:
    n, d, r = shape
    command = [str(executable), "-private-graph", "-variant", variant,
               "-n", str(n), "-d", str(d), "-r", str(r), "-repeats", str(repeats)]
    if opening_profile:
        command.append("-opening-profile")
    output, wall_ms, _ = profiled_child(command, env)
    rows = list(csv.DictReader(output.splitlines()))
    if [row["trial"] for row in rows] != [str(trial) for trial in range(1, repeats + 1)]:
        raise RuntimeError(f"unexpected trials for {shape} {variant}")
    for row in rows:
        if (int(row["n"]), int(row["d"]), int(row["r"]), row["variant"]) != (*shape, variant):
            raise RuntimeError("matrixbench returned mismatched metadata")
        if int(row["process_peak_rss_kib"]) <= 0:
            raise RuntimeError("matrixbench did not report an executable peak RSS")
        row["process_wall_ms"] = f"{wall_ms:.3f}"
    return rows


def summarize_matrix(rows: list[dict]) -> dict:
    first = rows[0]
    size = {name: int(first[name]) for name in BYTE_FIELDS}
    for row in rows:
        if any(int(row[name]) != value for name, value in size.items()):
            raise RuntimeError("proof layout changed within identical matrix trials")
    return {
        **{name: first[name] for name in ("n", "d", "r", "variant")},
        "samples": len(rows),
        **{name: f"{statistics.median(float(row[name]) for row in rows):.6f}" for name in TIME_FIELDS},
        "prove_min_ms": f"{min(float(row['prove_ms']) for row in rows):.6f}",
        "prove_max_ms": f"{max(float(row['prove_ms']) for row in rows):.6f}",
        **size,
        "proof_bytes": size["relation_bytes"] + size["opening_bytes"],
        "process_peak_rss_kib": first["process_peak_rss_kib"],
    }


def run_matrix(executable: Path, repeats: int, output: Path, env: dict[str, str]) -> None:
    for index, shape in enumerate(SHAPES):
        # Rotate the order so a single variant does not always run first in a shape.
        order = VARIANTS[index % len(VARIANTS):] + VARIANTS[:index % len(VARIANTS)]
        cases = {variant: matrix_case(executable, shape, variant, repeats, env) for variant in order}
        digests = {row["output_digest"] for rows in cases.values() for row in rows}
        if len(digests) != 1 or not re.fullmatch(r"[0-9a-f]{64}", next(iter(digests))):
            raise RuntimeError(f"matrix variants did not produce the same outputs for {shape}")
        raw = [row for variant in order for row in cases[variant]]
        append_csv(output / "matrix_trials.csv", raw)
        append_csv(output / "matrix_medians.csv", [summarize_matrix(cases[variant]) for variant in VARIANTS])
        print(f"Verified all three matrix variants at n={shape[0]}, d={shape[1]}, r={shape[2]}", flush=True)


def run_decoder(executable: Path, keys: Path, repeats: int, output: Path, env: dict[str, str],
                *, stage_profile: bool = False) -> None:
    with TemporaryDirectory(prefix="zkfed-phase5-") as directory:
        work = Path(directory)
        fixture, verifier = work / "fixture", work / "verifier"
        profiled_child([str(executable), "decoder-fixture", str(fixture)], env)
        verifier.mkdir()
        for source in (keys / "vk.bin", fixture / "plan.bin", fixture / "statement.bin"):
            shutil.copy2(source, verifier / source.name)

        samples = []
        verified_digest = None
        measured_env = {**env, "ZKFED_PROFILE_RSS": "1"}
        if stage_profile:
            measured_env["ZKFED_PROFILE_DECODER"] = "1"
        for trial in range(repeats + 1):
            proof = verifier / f"decoder-{trial}.bin"
            _, prove_ms, prove_log = profiled_child(
                [str(executable), "prove-decoder", str(keys), str(fixture / "statement.bin"),
                 str(fixture / "witness.json"), str(fixture / "membership.json"), str(proof)],
                measured_env,
            )
            answer, verify_ms, verify_log = profiled_child(
                [str(executable), "verify-decoder", str(verifier / "vk.bin"), str(verifier / "plan.bin"),
                 str(verifier / "statement.bin"), str(proof)],
                measured_env,
            )
            match = DECODER_VERIFICATION.search(answer)
            if match is None or int(match[4]) != proof.stat().st_size:
                raise RuntimeError("decoder did not report a verified bundle with the expected size")
            if verified_digest is not None and match[1] != verified_digest:
                raise RuntimeError("decoder statement changed between trials")
            verified_digest = match[1]
            if trial:
                row = {
                    "trial": trial,
                    "prove_wall_ms": f"{prove_ms:.3f}",
                    "verify_wall_ms": f"{verify_ms:.3f}",
                    "prove_peak_rss_kib": reported_rss(prove_log),
                    "verify_peak_rss_kib": reported_rss(verify_log),
                    "matrix_bytes": int(match[2]),
                    "arithmetic_bytes": int(match[3]),
                    "bundle_bytes": int(match[4]),
                }
                if stage_profile:
                    match = re.search(r"^ZKFED_DECODER_STAGES_MS=(.+)$", prove_log, re.MULTILINE)
                    stages = json.loads(match[1]) if match else {}
                    if (set(stages) != set(DECODER_STAGE_FIELDS) or
                            any(not 0 <= stage <= prove_ms for stage in stages.values()) or
                            sum(stages.values()) > prove_ms):
                        raise RuntimeError("decoder did not report consistent stage timings")
                    row.update({name: f"{stages[name]:.6f}" for name in DECODER_STAGE_FIELDS})
                    row["outside_stages_ms"] = f"{prove_ms - sum(stages.values()):.6f}"
                samples.append(row)
                append_csv(output / "decoder_trials.csv", [row])
                print(f"Verified decoder training bundle, trial {trial}/{repeats}", flush=True)
        numeric = {name: statistics.median(float(row[name]) for row in samples)
                   for name in samples[0] if name != "trial"}
        append_csv(output / "decoder_medians.csv", [{"samples": len(samples), **numeric}])


def main(args: argparse.Namespace) -> None:
    if platform.system() != "Linux":
        raise RuntimeError("the peak RSS measurements use Linux /proc/self/status")
    if not 1 <= args.samples <= 20 or not 1 <= args.decoder_samples <= 20 or args.threads < 1:
        raise ValueError("sample counts must be in [1,20] and threads positive")
    args.output.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads)}
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    matrixbench, decoder, keys = args.matrixbench.resolve(), args.decoder.resolve(), args.keys.resolve()
    metadata = {
        "platform": platform.system(),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "cpu": cpu,
        "available_logical_cpus": len(os.sched_getaffinity(0)),
        "gomaxprocs": args.threads,
        "warmups_per_configuration": 1,
        "matrix_samples": args.samples,
        "decoder_samples": args.decoder_samples,
        "matrix_rss_metric": "Linux /proc/self/status VmHWM",
        "decoder_rss_metric": "Linux /proc/self/status VmHWM",
        "matrixbench_sha256": hashlib.sha256(matrixbench.read_bytes()).hexdigest(),
        "decoder_binary_sha256": hashlib.sha256(decoder.read_bytes()).hexdigest(),
        "decoder_vk_sha256": hashlib.sha256((keys / "vk.bin").read_bytes()).hexdigest(),
    }
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    run_matrix(matrixbench, args.samples, args.output, env)
    run_decoder(decoder, keys, args.decoder_samples, args.output, env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrixbench", required=True, type=Path)
    parser.add_argument("--decoder", required=True, type=Path)
    parser.add_argument("--keys", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--decoder-samples", type=int, default=3)
    main(parser.parse_args())

