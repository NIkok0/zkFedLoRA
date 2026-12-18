"""Compare full decoder proof systems on one fixture and CPU."""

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

from .decoder_rank_bench import CONSTRAINTS, verify_failure
from .decoder_smoke import check_training_reference
from .phase5_bench import DECODER_VERIFICATION, append_csv, profiled_child
from .resident_bench import memory
from .resident_longrun import STAGE_FIELDS, read_stages, reject_wrong_path
from .resident_prover import resident_decoder_prover


PLAIN_STAGES = ("decoder_witness_and_parameters_ms", "groth16_witness_ms", "groth16_prove_ms", "bundle_write_ms")


def run(binary: Path, output: Path, samples: int, work: Path, modes: dict[str, Path],
        env: dict[str, str], *, fixture: Path | None = None) -> None:
    executable = str(binary.resolve())
    if fixture is None:
        fixture = work / "fixture"
        profiled_child([executable, "decoder-fixture", str(fixture)], env)
    check_training_reference(fixture)
    model = json.loads((fixture / "model.json").read_text(encoding="utf-8"))
    if (model["input_width"], model["output_width"]) != (8, 8):
        raise RuntimeError("expected the width-eight decoder")
    inputs = tuple(fixture / name for name in ("statement.bin", "witness.json", "membership.json"))
    verifier = work / "verifier"
    verifier.mkdir()
    for name in ("plan.bin", "statement.bin"):
        shutil.copy2(fixture / name, verifier)
    expected_digest = None
    for mode, keys in modes.items():
        plain = mode.startswith("plain-")
        vk = verifier / f"{mode}-vk.bin"
        shutil.copy2(keys / "vk.bin", vk)
        info, _, _ = profiled_child([executable, "decoder-constraints", str(keys)], env)
        constraints = CONSTRAINTS.search(info)
        if not constraints or int(constraints[1]) != 2:
            raise RuntimeError("expected the rank-two decoder")
        rows = []
        start = perf_counter()
        with resident_decoder_prover(Path(executable), keys, env=env, baseline=plain) as worker:
            startup_ms = (perf_counter() - start) * 1000
            rss_ready, _ = memory(worker.pid)
            for trial in range(samples + 1):
                proof = verifier / f"{mode}-{trial}.bin"
                offset = os.fstat(worker.log.fileno()).st_size
                start = perf_counter()
                worker.prove(*inputs, proof)
                elapsed = (perf_counter() - start) * 1000
                rss, peak = memory(worker.pid)
                stages = read_stages(worker, offset, elapsed, expected_fields=PLAIN_STAGES if plain else STAGE_FIELDS)
                command = "verify-decoder-baseline" if plain else "verify-decoder"
                answer, verify_ms, _ = profiled_child(
                    [executable, command, str(vk), str(verifier / "plan.bin"), str(verifier / "statement.bin"), str(proof)],
                    env,
                )
                layout = DECODER_VERIFICATION.search(answer)
                if not layout or int(layout[4]) != proof.stat().st_size or (int(layout[2]) == 0) != plain:
                    raise RuntimeError(f"unexpected verified bundle layout for {mode}")
                if expected_digest is None:
                    expected_digest = layout[1]
                if expected_digest != layout[1]:
                    raise RuntimeError("proof modes disagreed on the decoder statement")
                if trial:
                    row = dict(mode=mode, trial=trial, constraints=int(constraints[2]), request_ms=elapsed,
                               verify_ms=verify_ms, proof_bytes=int(layout[4]), matrix_bytes=int(layout[2]),
                               arithmetic_bytes=int(layout[3]), rss_kib=rss, peak_rss_kib=peak)
                    row.update({name: stages.pop(name, 0.0) for name in STAGE_FIELDS})
                    row.update(stages)
                    rows.append(row)
                    append_csv(output / "proof_trials.csv", [row])
                print(f"Verified {mode} {'warmup' if trial == 0 else f'{trial}/{samples}'}", flush=True)
            changed = bytearray((verifier / "statement.bin").read_bytes())
            changed[-34] ^= 1
            different = verifier / "different-final-adapter.bin"
            different.write_bytes(changed)
            verify_failure(
                [executable, command, str(vk), str(verifier / "plan.bin"), str(different), str(proof)],
                env, "invalid plain decoder proof" if plain else "invalid linked tensor opening",
            )
            negative = work / f"{mode}-negative"
            negative.mkdir()
            reject_wrong_path(worker, inputs, negative)
            print(f"Rejected wrong Merkle path with {mode}", flush=True)
        fields = tuple(name for name in rows[0] if name not in ("mode", "trial", "constraints"))
        append_csv(output / "proof_medians.csv", [{
            "mode": mode, "samples": len(rows), "constraints": int(constraints[2]),
            "startup_ms": startup_ms, "rss_ready_kib": rss_ready,
            **{name: statistics.median(row[name] for row in rows) for name in fields},
            "request_min_ms": min(row["request_ms"] for row in rows),
            "request_max_ms": max(row["request_ms"] for row in rows),
        }])


def main(args: argparse.Namespace) -> None:
    if platform.system() != "Linux" or not 1 <= args.samples <= 20 or args.threads < 1:
        raise ValueError("expected Linux, 1–20 samples and positive thread count")
    args.output.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads), "ZKFED_PROFILE_DECODER": "1",
           "ZKFED_DECODER_MATRIX": "low-rank-batched"}
    env.pop("ZKFED_PROFILE_RSS", None)
    modes = {"plain-low-rank": args.low_rank_keys.resolve(), "linked-low-rank-batched": args.linked_keys.resolve(),
             "plain-dense": args.dense_keys.resolve()}
    files = {"executable": args.executable, **{
        f"{mode}/{name}": keys / name for mode, keys in modes.items() for name in ("circuit.bin", "pk.bin", "vk.bin")
    }}
    hashes = {}
    for name, path in files.items():
        with path.open("rb") as file:
            hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    parameters = {
        "cpu": cpu, "kernel": platform.release(), "logical_cpus": len(os.sched_getaffinity(0)),
        "gomaxprocs": args.threads, "warmup_per_mode": 1, "samples_per_mode": args.samples,
        "mode_order": list(modes), "sha256": hashes,
    }
    (args.output / "environment.json").write_text(json.dumps(parameters, indent=2) + "\n", encoding="utf-8")
    with TemporaryDirectory(prefix="zkfed-decoder-baselines-") as directory:
        run(args.executable, args.output, args.samples, Path(directory), modes, env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("executable", "linked-keys", "low-rank-keys", "dense-keys", "output"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
