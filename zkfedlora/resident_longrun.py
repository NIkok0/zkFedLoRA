"""Verify and profile a sequence of proofs produced by one resident decoder."""

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

from .linked_smoke import flip
from .phase5_bench import DECODER_VERIFICATION, append_csv, profiled_child
from .resident_bench import memory
from .resident_prover import DecoderProverRejected, ResidentDecoderProver, resident_decoder_prover


STAGE_PREFIX = b"ZKFED_DECODER_STAGES_MS="
STAGE_FIELDS = (
    "decoder_witness_and_parameters_ms", "matrix_proof_ms", "bridge_and_decoder_assignment_ms",
    "groth16_witness_ms", "groth16_prove_ms", "bundle_write_ms",
)
GNARK_EVENTS = {
    "constraint system solver done": "groth16_solve_ms",
    "prover done": "groth16_after_solve_ms",
}


def read_stages(worker: ResidentDecoderProver, offset: int, wall_ms: float, *,
                expected_fields: tuple[str, ...] = STAGE_FIELDS) -> dict[str, float]:
    # pread reads the completed request's log span without moving the child's write offset.
    fd = worker.log.fileno()
    raw = os.pread(fd, os.fstat(fd).st_size - offset, offset)
    stages = None
    details = {}
    for line in raw.splitlines():
        if line.startswith(STAGE_PREFIX):
            if stages is not None:
                raise RuntimeError("worker emitted more than one decoder stage profile")
            stages = json.loads(line[len(STAGE_PREFIX):])
        elif line.startswith(b"{"):
            event = json.loads(line)
            stage = GNARK_EVENTS.get(event.get("message"))
            if stage:
                if stage in details:
                    raise RuntimeError(f"worker emitted duplicate {stage} event")
                details[stage] = event["took"]
    if stages is None or set(stages) != set(expected_fields) or set(details) != set(GNARK_EVENTS.values()):
        raise RuntimeError("worker did not report the expected decoder and gnark timing stages")
    if any(not math.isfinite(value) or value < 0 for value in (*stages.values(), *details.values())):
        raise RuntimeError("worker emitted an invalid duration")
    prover_remainder = stages["groth16_prove_ms"] - sum(details.values())
    wall_remainder = wall_ms - sum(stages.values())
    if min(prover_remainder, wall_remainder) < 0:
        raise RuntimeError("decoder stage timings exceed their enclosing wall time")
    return {**stages, **details, "groth16_other_ms": prover_remainder, "request_other_ms": wall_remainder}


def reject_wrong_path(worker: ResidentDecoderProver, inputs: tuple[Path, ...], work: Path) -> float:
    statement, witness, membership = inputs
    changed = json.loads(membership.read_text(encoding="utf-8"))
    changed["siblings"][0] = flip(bytes.fromhex(changed["siblings"][0]), -1).hex()
    altered, rejected = work / "wrong-membership.json", work / "rejected.bin"
    altered.write_text(json.dumps(changed), encoding="utf-8")
    started = perf_counter()
    try:
        worker.prove(statement, witness, altered, rejected)
    except DecoderProverRejected as error:
        if "constraint" not in str(error) or rejected.exists():
            raise RuntimeError("expected a Merkle constraint failure without a bundle") from error
    else:
        raise RuntimeError("worker accepted an incorrect Merkle path")
    return (perf_counter() - started) * 1000


def run(args: argparse.Namespace, work: Path, env: dict[str, str]) -> None:
    executable, keys = args.executable.resolve(), args.keys.resolve()
    fixture, verifier = work / "fixture", work / "verifier"
    profiled_child([str(executable), "decoder-round-fixture", str(fixture)], env)
    verifier.mkdir()
    shutil.copy2(keys / "vk.bin", verifier)
    clients = (7, 9, 11)
    inputs, public = {}, {}
    for client in clients:
        private = fixture / "clients" / f"client-{client}"
        client_public = verifier / f"client-{client}"
        client_public.mkdir()
        for name in ("plan.bin", "statement.bin"):
            shutil.copy2(private / name, client_public)
        inputs[client] = tuple(private / name for name in ("statement.bin", "witness.json", "membership.json"))
        public[client] = (client_public / "plan.bin", client_public / "statement.bin")
    samples, checked = [], {}
    bundle_layout = None
    started = perf_counter()
    with resident_decoder_prover(executable, keys, env=env) as worker:
        startup_ms = (perf_counter() - started) * 1000
        rss_ready, peak_ready = memory(worker.pid)
        for index in range(1, args.requests + 1):
            client = clients[(index - 1) % len(clients)]
            if index == args.requests // 2 + 1:
                invalid_ms = reject_wrong_path(worker, inputs[client], work)
                print(f"Rejected invalid request after {index - 1} valid proofs", flush=True)
            bundle = verifier / f"decoder-{index:02}.bin"
            offset = os.fstat(worker.log.fileno()).st_size
            started = perf_counter()
            worker.prove(*inputs[client], bundle)
            wall_ms = (perf_counter() - started) * 1000
            rss, high_water = memory(worker.pid)
            stages = read_stages(worker, offset, wall_ms)
            answer, verify_ms, _ = profiled_child(
                [str(executable), "verify-decoder", str(verifier / "vk.bin"), *map(str, public[client]), str(bundle)],
                env,
            )
            match = DECODER_VERIFICATION.search(answer)
            if match is None or int(match[4]) != bundle.stat().st_size:
                raise RuntimeError("independent verifier did not accept the expected bundle")
            if bundle_layout is None:
                bundle_layout = match.groups()[1:]
            if checked.setdefault(client, match[1]) != match[1] or bundle_layout != match.groups()[1:]:
                raise RuntimeError("the statement digest or bundle layout unexpectedly changed")
            row = dict(request=index, fixture_client=client, proof_wall_ms=wall_ms, verify_wall_ms=verify_ms,
                       bundle_bytes=int(match[4]), rss_kib=rss, peak_rss_kib=high_water, **stages)
            samples.append(row)
            append_csv(args.output / "requests.csv", [row])
            print(f"Verified request {index}/{args.requests} ({wall_ms / 1000:.2f} s)", flush=True)
        if len(set(checked.values())) != len(clients):
            raise RuntimeError("the workload did not prove each distinct fixture statement")
        sleep(args.idle_seconds)
        rss_idle, peak_idle = memory(worker.pid)

    summary = {
        "valid_requests": len(samples), "rejected_after_valid_requests": args.requests // 2,
        "rejection_wall_ms": invalid_ms, "distinct_statements": len(checked), "startup_ms": startup_ms,
        "rss_ready_kib": rss_ready, "peak_rss_ready_kib": peak_ready,
        "rss_idle_kib": rss_idle, "peak_rss_idle_kib": peak_idle, "idle_seconds": args.idle_seconds,
    }
    for label, group in (("all_valid", samples), ("after_first", samples[1:])):
        wall = sorted(row["proof_wall_ms"] for row in group)
        summary[label] = {
            "samples": len(group), "p50_ms": statistics.median(wall),
            "p95_nearest_rank_ms": wall[math.ceil(0.95 * len(wall)) - 1],
            "median_rss_kib": statistics.median(row["rss_kib"] for row in group),
            "max_sampled_rss_kib": max(row["rss_kib"] for row in group),
            "peak_rss_kib": max(row["peak_rss_kib"] for row in group),
            "median_stages_ms": {stage: statistics.median(row[stage] for row in group) for stage in stages},
            "median_stage_fraction_of_wall": {
                stage: statistics.median(row[stage] / row["proof_wall_ms"] for row in group)
                for stage in ("groth16_solve_ms", "groth16_after_solve_ms", "matrix_proof_ms")
            },
        }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main(args: argparse.Namespace) -> None:
    if platform.system() != "Linux":
        raise RuntimeError("RSS measurements require Linux /proc")
    if args.requests < 3 or args.threads < 1 or not math.isfinite(args.idle_seconds) or args.idle_seconds < 0:
        raise ValueError("expected at least three requests, positive threads and finite nonnegative idle seconds")
    args.output.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads), "ZKFED_PROFILE_DECODER": "1"}
    env.pop("ZKFED_PROFILE_RSS", None)
    paths = {"decoder": args.executable, **{name: args.keys / f"{name}.bin" for name in ("circuit", "pk", "vk")}}
    hashes = {}
    for name, path in paths.items():
        with path.open("rb") as file:
            hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    metadata = {
        "kernel": platform.release(), "machine": platform.machine(), "cpu": cpu,
        "available_logical_cpus": len(os.sched_getaffinity(0)), "gomaxprocs": args.threads, "sha256": hashes,
    }
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    with TemporaryDirectory(prefix="zkfed-resident-longrun-") as directory:
        run(args, Path(directory), env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--keys", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--idle-seconds", type=float, default=10)
    main(parser.parse_args())
