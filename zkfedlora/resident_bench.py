"""Measure fresh-process and resident decoder proofs on the same CPU and keys."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .phase5_bench import DECODER_VERIFICATION, append_csv, profiled_child, reported_rss
from .resident_prover import resident_decoder_prover


def memory(pid: int) -> tuple[int, int]:
    fields = dict(line.split(":", 1) for line in Path(f"/proc/{pid}/status").read_text().splitlines())
    return tuple(int(fields[name].split()[0]) for name in ("VmRSS", "VmHWM"))


def run_trials(args: argparse.Namespace, work: Path, env: dict) -> None:
    executable, keys = args.executable.resolve(), args.keys.resolve()
    fixture, verifier = work / "fixture", work / "verifier"
    profiled_child([str(executable), "decoder-fixture", str(fixture)], env)
    verifier.mkdir()
    for source in (keys / "vk.bin", fixture / "plan.bin", fixture / "statement.bin"):
        shutil.copy2(source, verifier / source.name)
    inputs = [fixture / name for name in ("statement.bin", "witness.json", "membership.json")]
    expected = None

    def verify(proof: Path) -> tuple[float, int]:
        nonlocal expected
        stdout, elapsed, _ = profiled_child(
            [str(executable), "verify-decoder", str(verifier / "vk.bin"), str(verifier / "plan.bin"),
             str(verifier / "statement.bin"), str(proof)], env,
        )
        match = DECODER_VERIFICATION.search(stdout)
        if match is None or int(match[4]) != proof.stat().st_size:
            raise RuntimeError("independent verification did not accept the bundle")
        if expected is None:
            expected = match.groups()
        if match.groups() != expected:
            raise RuntimeError("the measured statement or bundle layout changed")
        return elapsed, int(match[4])

    def cold(path: Path) -> tuple[float, int]:
        _, elapsed, log = profiled_child(
            [str(executable), "prove-decoder", str(keys), *map(str, inputs), str(path)],
            {**env, "ZKFED_PROFILE_RSS": "1"},
        )
        return elapsed, reported_rss(log)

    warmup = verifier / "warmup.bin"
    cold(warmup)
    verify(warmup)
    print("Verified untimed fresh-process warmup", flush=True)
    rows, sessions = [], []
    for trial in range(1, args.samples + 1):
        path = verifier / f"fresh-{trial}.bin"
        elapsed, peak = cold(path)
        verified, size = verify(path)
        row = dict(mode="fresh_cli", session=trial, request=1, prove_wall_ms=elapsed, verify_wall_ms=verified,
                   bundle_bytes=size, rss_after_kib="", peak_rss_kib=peak)
        rows.append(row)
        append_csv(args.output / "proof_trials.csv", [row])
        print(f"Verified fresh-process proof {trial}/{args.samples}", flush=True)

        start = perf_counter()
        with resident_decoder_prover(executable, keys, env=env) as worker:
            startup = (perf_counter() - start) * 1000
            rss_ready, peak_ready = memory(worker.pid)
            for index in range(1, args.requests + 1):
                proof = verifier / f"resident-{trial}-{index}.bin"
                start = perf_counter()
                worker.prove(*inputs, proof)
                elapsed = (perf_counter() - start) * 1000
                rss, peak = memory(worker.pid)
                verified, size = verify(proof)
                mode = "resident_first" if index == 1 else "resident_reused"
                row = dict(mode=mode, session=trial, request=index, prove_wall_ms=elapsed,
                           verify_wall_ms=verified, bundle_bytes=size, rss_after_kib=rss, peak_rss_kib=peak)
                rows.append(row)
                append_csv(args.output / "proof_trials.csv", [row])
                if index == 1:
                    session = dict(session=trial, startup_ms=startup, startup_plus_first_ms=startup + elapsed,
                                   rss_ready_kib=rss_ready, peak_rss_ready_kib=peak_ready)
                    sessions.append(session)
                    append_csv(args.output / "startup_trials.csv", [session])
        print(f"Verified {args.requests} proofs from resident session {trial}/{args.samples}", flush=True)

    summary = []
    for mode in ("fresh_cli", "resident_first", "resident_reused"):
        group = [row for row in rows if row["mode"] == mode]
        summary.append({"mode": mode, "samples": len(group), **{
            field: statistics.median(row[field] for row in group) if group[0][field] != "" else ""
            for field in ("prove_wall_ms", "verify_wall_ms", "bundle_bytes", "rss_after_kib", "peak_rss_kib")
        }})
    append_csv(args.output / "proof_medians.csv", summary)
    append_csv(args.output / "startup_medians.csv", [{"samples": len(sessions), **{
        name: statistics.median(row[name] for row in sessions) for name in sessions[0] if name != "session"
    }}])


def main(args: argparse.Namespace) -> None:
    if platform.system() != "Linux":
        raise RuntimeError("RSS measurements require Linux /proc")
    if not (1 <= args.samples <= 20 and 2 <= args.requests <= 20 and args.threads > 0):
        raise ValueError("expected 1–20 samples, 2–20 requests per worker, and a positive thread count")
    args.output.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads)}
    env.pop("ZKFED_PROFILE_DECODER", None)
    env.pop("ZKFED_PROFILE_RSS", None)
    files = {"decoder": args.executable, **{name: args.keys / f"{name}.bin" for name in ("circuit", "pk", "vk")}}
    hashes = {}
    for name, path in files.items():
        with path.open("rb") as file:
            hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    metadata = {
        "kernel": platform.release(), "machine": platform.machine(), "cpu": cpu,
        "available_logical_cpus": len(os.sched_getaffinity(0)), "gomaxprocs": args.threads,
        "sessions": args.samples, "requests_per_resident_session": args.requests,
        "fresh_process_warmups": 1, "sha256": hashes,
    }
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    with TemporaryDirectory(prefix="zkfed-resident-bench-") as directory:
        run_trials(args, Path(directory), env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--keys", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--requests", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
