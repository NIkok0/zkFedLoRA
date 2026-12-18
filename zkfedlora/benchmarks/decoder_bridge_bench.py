"""Measure draft bridge digest reuse with interleaved resident workers."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .decoder_baseline_bench import PLAIN_STAGES
from .decoder_constraint_bench import profile
from .decoder_rank_bench import CONSTRAINTS, verify_failure
from .decoder_smoke import check_training_reference
from .phase5_bench import DECODER_VERIFICATION, append_csv, profiled_child
from .resident_bench import memory
from .resident_longrun import STAGE_FIELDS, read_stages, reject_wrong_path
from .resident_prover import resident_decoder_prover


def key_domain_cardinality(path: Path) -> int:
    # The pinned gnark BN254 proving key starts with its FFT domain.
    # The domain encoding starts with its big-endian uint64 cardinality.
    with path.open("rb") as handle:
        header = handle.read(8)
    cardinality = int.from_bytes(header, "big")
    if len(header) != 8 or cardinality == 0 or cardinality & (cardinality - 1):
        raise RuntimeError(f"invalid proving-key domain in {path}")
    return cardinality


def run(args: argparse.Namespace, work: Path, configs: dict, env: dict[str, str], *,
        fixtures: dict[str, Path] | None = None,
        fixed_bases: dict[str, Path] | None = None,
        cross_proof_diagnostic: str = "invalid linked training frame",
        expected_rank: int = 2,
        compared: tuple[str, str] = ("full-bridge", "reuse-bridge"), width: int = 8) -> None:
    verifier = work / "verifier"
    if fixtures is None:
        fixture = work / "fixture"
        profiled_child([str(configs[compared[0]][0]), "decoder-fixture", str(fixture)], env)
        fixtures = dict.fromkeys(configs, fixture)
    for fixture in dict.fromkeys(fixtures.values()):
        model = json.loads((fixture / "model.json").read_text(encoding="utf-8"))
        if (model["input_width"], model["output_width"]) != (width, max(4, width)):
            raise RuntimeError(f"expected model width {width}")
        check_training_reference(fixture)
    verifier.mkdir()
    counts, commands, inputs = {}, {}, {}
    for mode, (exe, keys) in configs.items():
        fixture = fixtures[mode]
        inputs[mode] = tuple(fixture / name for name in ("statement.bin", "witness.json", "membership.json"))
        stdout, _, _ = profiled_child([str(exe), "decoder-constraints", str(keys)], env)
        match = CONSTRAINTS.search(stdout)
        if not match or int(match[1]) != expected_rank:
            raise RuntimeError(f"expected a rank-{expected_rank} decoder")
        counts[mode] = int(match[2])
        local = verifier / mode
        local.mkdir()
        for source in (keys / "vk.bin", fixture / "plan.bin", fixture / "statement.bin"):
            shutil.copy2(source, local)
        command = "verify-decoder-baseline" if mode.startswith("plain-") else "verify-decoder"
        commands[mode] = [str(exe), command, *(str(local / name) for name in ("vk.bin", "plan.bin", "statement.bin"))]

    modes = tuple(configs)
    rows = defaultdict(list)
    startup = {}
    expected_digests = {}
    first_proofs = {}
    with ExitStack() as stack:
        workers = {}
        for mode, (exe, keys) in configs.items():
            start = perf_counter()
            worker = stack.enter_context(resident_decoder_prover(
                exe, keys, env=env, baseline=mode.startswith("plain-"),
            ))
            startup[mode] = ((perf_counter() - start) * 1000, memory(worker.pid)[0])
            workers[mode] = worker
        for trial in range(args.blocks + 1):
            rotated = trial % len(modes)
            order = modes[rotated:] + modes[:rotated]
            for position, mode in enumerate(order, 1):
                worker = workers[mode]
                plain = mode.startswith("plain-")
                proof = verifier / f"{mode}-{trial}.bin"
                offset = os.fstat(worker.log.fileno()).st_size
                start = perf_counter()
                worker.prove(*inputs[mode], proof)
                elapsed = (perf_counter() - start) * 1000
                rss, peak = memory(worker.pid)
                stages = read_stages(worker, offset, elapsed, expected_fields=PLAIN_STAGES if plain else STAGE_FIELDS)
                reply, verify_ms, _ = profiled_child([*commands[mode], str(proof)], env)
                layout = DECODER_VERIFICATION.search(reply)
                if not layout or int(layout[4]) != proof.stat().st_size or (int(layout[2]) == 0) != plain:
                    raise RuntimeError(f"unexpected verified proof format for {mode}")
                if expected_digests.setdefault(fixtures[mode], layout[1]) != layout[1]:
                    raise RuntimeError("bridge policies disagree on the public decoder statement")
                if trial:
                    row = dict(mode=mode, block=trial, order=position, constraints=counts[mode], request_ms=elapsed,
                               verify_ms=verify_ms, proof_bytes=int(layout[4]), matrix_bytes=int(layout[2]),
                               arithmetic_bytes=int(layout[3]), rss_kib=rss, peak_rss_kib=peak)
                    row.update({stage: stages.pop(stage, 0.0) for stage in STAGE_FIELDS})
                    row.update(stages)
                    rows[mode].append(row)
                    append_csv(args.output / "proof_trials.csv", [row])
                else:
                    first_proofs[mode] = proof
            print(f"Verified all bridge modes, {'warmup' if trial == 0 else f'block {trial}/{args.blocks}'}", flush=True)
        plain_pair = compared[0].startswith("plain-")
        if plain_pair:
            plain, linked = compared
            verify_failure([*commands[linked], str(first_proofs[plain])], env, "invalid linked training frame")
        else:
            for one, other in (compared, compared[::-1]):
                if fixtures[one] == fixtures[other]:
                    verify_failure([*commands[one], str(first_proofs[other])], env, cross_proof_diagnostic)
                else:
                    verify_failure([*commands[one][:3], *commands[other][3:], str(first_proofs[other])],
                                   env, "invalid decoder statement framing")
                    verify_failure([*commands[one], str(first_proofs[other])], env, "invalid linked tensor opening")
        reject_wrong_path(workers[compared[1]], inputs[compared[1]], work)
        print("Rejected incompatible proofs and a wrong Merkle path", flush=True)

    for mode, batch in rows.items():
        fields = tuple(name for name in batch[0] if name not in ("mode", "block", "order", "constraints"))
        append_csv(args.output / "proof_medians.csv", [{
            "mode": mode, "samples": len(batch), "constraints": counts[mode],
            "startup_ms": startup[mode][0], "rss_ready_kib": startup[mode][1],
            **{name: statistics.median(row[name] for row in batch) for name in fields},
            "request_min_ms": min(row["request_ms"] for row in batch),
            "request_max_ms": max(row["request_ms"] for row in batch),
        }])
        exe, _ = configs[mode]
        circuit_mode = "linked"
        if mode.startswith("plain-dense"):
            circuit_mode = "plain-dense"
        elif mode.startswith("plain-"):
            circuit_mode = "plain-low-rank"
        measured = profile(exe, width, circuit_mode, env, (fixed_bases or {}).get(mode), expected_rank=expected_rank)
        if measured[-1]["cumulative"] != counts[mode]:
            raise RuntimeError("constraint profile does not match the proving key")
        append_csv(args.output / "constraints.csv", [{"bridge_mode": mode, **stage} for stage in measured])

    for full, reuse in zip(rows[compared[0]], rows[compared[1]], strict=True):
        if full["block"] != reuse["block"] or (not plain_pair and full["proof_bytes"] != reuse["proof_bytes"]):
            raise RuntimeError("bridge variants have a different proof layout")
        append_csv(args.output / "paired_bridge.csv", [{
            "block": full["block"], "request_saved_ms": full["request_ms"] - reuse["request_ms"],
            "groth16_saved_ms": full["groth16_prove_ms"] - reuse["groth16_prove_ms"],
        }])


def record_environment(args: argparse.Namespace, configs: dict, binaries: dict[str, Path], **details) -> dict[str, str]:
    if platform.system() != "Linux" or not 1 <= args.blocks <= 30 or args.threads < 1:
        raise ValueError("expected Linux, 1–30 blocks and positive thread count")
    args.output.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads), "ZKFED_PROFILE_DECODER": "1",
           "ZKFED_DECODER_MATRIX": "low-rank-batched"}
    env.pop("ZKFED_PROFILE_RSS", None)
    files = {**binaries, **{
        f"{mode}/{part}": keys / part for mode, (_, keys) in configs.items() for part in ("circuit.bin", "pk.bin", "vk.bin")
    }}
    digests = {}
    for name, file in files.items():
        with file.open("rb") as handle:
            digests[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    metadata = {"cpu": cpu, "kernel": platform.release(), "gomaxprocs": args.threads,
                "blocks": args.blocks, "warmups_per_mode": 1, "initial_order": list(configs), "sha256": digests,
                "fft_domain_cardinality": {mode: key_domain_cardinality(keys / "pk.bin")
                                           for mode, (_, keys) in configs.items()}, **details}
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return env


def main(args: argparse.Namespace) -> None:
    configs = {
        "plain-low-rank": (args.full.resolve(), args.plain_keys.resolve()),
        "full-bridge": (args.full.resolve(), args.full_keys.resolve()),
        "reuse-bridge": (args.reuse.resolve(), args.reuse_keys.resolve()),
    }
    env = record_environment(args, configs, {"full_binary": args.full, "reuse_binary": args.reuse})
    with TemporaryDirectory(prefix="zkfed-decoder-bridge-") as directory:
        run(args, Path(directory), configs, env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("full", "reuse", "full-keys", "plain-keys", "reuse-keys", "output"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    parser.add_argument("--blocks", type=int, default=7)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
