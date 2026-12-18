"""Compare IPA folding kernels and profile the fixed decoder on one host."""

import argparse
import hashlib
import json
import os
import platform
import statistics
from pathlib import Path

from .phase5_bench import BYTE_FIELDS, SHAPES, VARIANTS, append_csv, matrix_case, run_decoder, summarize_matrix


PROFILE_SHAPES = ((8, 32, 2), (8, 64, 2))
OPENING_STAGES = (
    "statement_ms", "mle_ms", "evaluation_msm_ms", "witness_checks_ms", "mask_response_ms",
    "ipa_cross_terms_ms", "ipa_scalar_fold_ms", "ipa_generator_fold_ms", "opening_encode_ms",
)


def opening_profiles(builds: dict[str, Path], args: argparse.Namespace, env: dict[str, str]) -> None:
    for shape in PROFILE_SHAPES:
        for build, executable in builds.items():
            rows = matrix_case(executable, shape, "low-rank-batched", args.samples, env, opening_profile=True)
            for row in rows:
                total = float(row["prove_openings_ms"])
                times = [float(row[name]) for name in OPENING_STAGES]
                if any(not 0 <= time <= total for time in times) or sum(times) > total:
                    raise RuntimeError(f"inconsistent opening stage timings for {build} {shape}")
                row.update(build=build, outside_stages_ms=f"{total - sum(times):.6f}")
            append_csv(args.output / "opening_trials.csv", rows)
            fields = ("prove_ms", "prove_openings_ms", *OPENING_STAGES, "outside_stages_ms")
            fold_shares = [100 * float(row["ipa_generator_fold_ms"]) / float(row["prove_openings_ms"])
                           for row in rows]
            append_csv(args.output / "opening_medians.csv", [{
                "build": build, "n": shape[0], "d": shape[1], "r": shape[2], "samples": len(rows),
                **{name: f"{statistics.median(float(row[name]) for row in rows):.6f}" for name in fields},
                "ipa_generator_fold_pct": f"{statistics.median(fold_shares):.3f}",
            }])


def compare_matrix(builds: dict[str, Path], args: argparse.Namespace, env: dict[str, str]) -> None:
    for index, shape in enumerate(SHAPES):
        order = VARIANTS[index % len(VARIANTS):] + VARIANTS[:index % len(VARIANTS)]
        digests = set()
        for position, variant in enumerate(order):
            # Alternate which binary runs first while holding the machine and shape fixed.
            names = list(builds)
            if (index + position) % 2:
                names.reverse()
            rows = {name: matrix_case(builds[name], shape, variant, args.samples, env) for name in names}
            digests.update(row["output_digest"] for trials in rows.values() for row in trials)
            medians = {name: summarize_matrix(trials) for name, trials in rows.items()}
            before, after = medians["separate"], medians["joint"]
            if any(before[field] != after[field] for field in BYTE_FIELDS):
                raise RuntimeError(f"the proof layout changed for {shape} {variant}")
            for name, trials in rows.items():
                append_csv(args.output / "matrix_trials.csv", [{**row, "build": name} for row in trials])
                append_csv(args.output / "matrix_medians.csv", [{**medians[name], "build": name}])
            append_csv(args.output / "matrix_comparison.csv", [{
                **{name: before[name] for name in ("n", "d", "r", "variant", "samples", "proof_bytes")},
                **{f"{name}_{phase}": row[name] for name in ("prove_ms", "prove_openings_ms", "verify_ms")
                   for phase, row in (("before", before), ("after", after))},
                "prove_reduction_pct": f"{100 * (1 - float(after['prove_ms']) / float(before['prove_ms'])):.3f}",
            }])
        if len(digests) != 1:
            raise RuntimeError(f"matrix outputs differ across builds or variants for {shape}")
        print(f"Verified both kernels and all three matrix variants at {shape}", flush=True)


def main(args: argparse.Namespace) -> None:
    if platform.system() != "Linux":
        raise RuntimeError("peak RSS measurements require Linux")
    if not 1 <= args.samples <= 20 or not 1 <= args.decoder_samples <= 20 or args.threads < 1:
        raise ValueError("sample counts must be in [1,20] and threads positive")
    builds = {"separate": args.baseline.resolve(), "joint": args.matrixbench.resolve()}
    decoder, keys = args.decoder.resolve(), args.keys.resolve()
    args.output.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads)}
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    files = {**builds, "decoder": decoder, "decoder_pk": keys / "pk.bin", "decoder_vk": keys / "vk.bin"}
    hashes = {}
    for name, path in files.items():
        with path.open("rb") as file:
            hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()
    metadata = {
        "platform": platform.system(), "kernel": platform.release(), "machine": platform.machine(), "cpu": cpu,
        "available_logical_cpus": len(os.sched_getaffinity(0)), "gomaxprocs": args.threads,
        "warmups_per_configuration": 1, "matrix_samples": args.samples, "decoder_samples": args.decoder_samples,
        "sha256": hashes,
    }
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    opening_profiles(builds, args, env)
    compare_matrix(builds, args, env)
    run_decoder(decoder, keys, args.decoder_samples, args.output, env, stage_profile=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--matrixbench", required=True, type=Path)
    parser.add_argument("--decoder", required=True, type=Path)
    parser.add_argument("--keys", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--decoder-samples", type=int, default=3)
    main(parser.parse_args())
