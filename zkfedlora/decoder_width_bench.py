"""Compare decoder width and interleave matrix policies within each resident prover."""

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
from .phase5_bench import DECODER_VERIFICATION, VARIANTS, append_csv, matrix_case, profiled_child, summarize_matrix
from .resident_bench import memory
from .resident_longrun import read_stages
from .resident_prover import resident_decoder_prover


def benchmark_matrix(args: argparse.Namespace, env: dict) -> dict:
    sizes = {}
    for model_width, projection in ((3, 4), (8, 8)):
        digests = set()
        for variant in VARIANTS:
            rows = matrix_case(args.matrixbench.resolve(), (2, projection, 2), variant, args.samples, env)
            digests.update(row["output_digest"] for row in rows)
            median = summarize_matrix(rows)
            sizes[model_width, variant] = median["proof_bytes"]
            append_csv(args.output / "matrix_trials.csv", [{"model_width": model_width, **row} for row in rows])
            append_csv(args.output / "matrix_medians.csv", [{"model_width": model_width, **median}])
        if len(digests) != 1:
            raise RuntimeError(f"matrix variants disagree at model width {model_width}")
        print(f"Verified standalone matrix variants at projection width {projection}", flush=True)
    return sizes


def benchmark_decoders(args: argparse.Namespace, work: Path, env: dict, sizes: dict) -> None:
    configs = {8: (args.wide.resolve(), args.wide_keys.resolve()), 3: (args.narrow.resolve(), args.narrow_keys.resolve())}
    for width, (executable, keys) in configs.items():
        fixture, verifier = work / f"fixture-{width}", work / f"verifier-{width}"
        profiled_child([str(executable), "decoder-fixture", str(fixture)], env)
        model = json.loads((fixture / "model.json").read_text(encoding="utf-8"))
        if (model["input_width"], model["output_width"]) != (width, max(4, width)):
            raise RuntimeError(f"unexpected model configuration for width {width}")
        check_training_reference(fixture)
        print(f"Python reference matched forward, gradients and update at width {width}", flush=True)

        stdout, _, _ = profiled_child([str(executable), "decoder-constraints", str(keys)], env)
        match = CONSTRAINTS.search(stdout)
        if not match or int(match[1]) != 2:
            raise RuntimeError(f"expected rank two at width {width}")
        constraints = int(match[2])
        verifier.mkdir()
        for source in (keys / "vk.bin", fixture / "plan.bin", fixture / "statement.bin"):
            shutil.copy2(source, verifier)
        private = tuple(fixture / name for name in ("statement.bin", "witness.json", "membership.json"))
        public = tuple(str(verifier / name) for name in ("vk.bin", "plan.bin", "statement.bin"))

        proof_env = {**env, "ZKFED_PROFILE_DECODER": "1"}
        start = perf_counter()
        digest, rows = None, []
        with resident_decoder_prover(executable, keys, env=proof_env) as worker:
            startup_ms = (perf_counter() - start) * 1000
            rss_ready, _ = memory(worker.pid)
            for trial in range(args.samples + 1):
                start_index = (len(VARIANTS) - 1 + trial) % len(VARIANTS)
                order = VARIANTS[start_index:] + VARIANTS[:start_index]
                for order_index, variant in enumerate(order, 1):
                    bundle = verifier / f"{trial}-{variant}.bin"
                    offset = os.fstat(worker.log.fileno()).st_size
                    start = perf_counter()
                    worker.prove(*private, bundle, variant=variant)
                    wall_ms = (perf_counter() - start) * 1000
                    rss, peak = memory(worker.pid)
                    stages = read_stages(worker, offset, wall_ms)
                    verify_env = {**env, "ZKFED_DECODER_MATRIX": variant}
                    verify = [str(executable), "verify-decoder", *public, str(bundle)]
                    answer, verify_ms, _ = profiled_child(verify, verify_env)
                    match = DECODER_VERIFICATION.search(answer)
                    if (not match or int(match[2]) != sizes[width, variant]
                            or int(match[4]) != bundle.stat().st_size):
                        raise RuntimeError(f"unexpected bundle layout at width {width}, {variant}")
                    if digest is None:
                        digest = match[1]
                        if width == 8:
                            verify_failure([str(configs[3][0]), "verify-decoder", *public, str(bundle)],
                                           verify_env, "different arithmetic configuration")
                            verify_failure(verify, {**env, "ZKFED_DECODER_MATRIX": "dense-per-point"},
                                           "invalid LoRA matrix proof")
                    if match[1] != digest:
                        raise RuntimeError(f"matrix policy changed the decoder statement at width {width}")
                    if trial:
                        row = dict(model_width=width, projection_width=model["output_width"], rank=2,
                                   constraints=constraints, variant=variant, trial=trial, order=order_index,
                                   request_ms=wall_ms, verify_ms=verify_ms, rss_kib=rss, worker_peak_rss_kib=peak,
                                   matrix_bytes=int(match[2]), arithmetic_bytes=int(match[3]),
                                   bundle_bytes=int(match[4]), **stages)
                        rows.append(row)
                        append_csv(args.output / "decoder_trials.csv", [row])
                print(f"Verified width {width}: {'warmup' if not trial else f'measured block {trial}/{args.samples}'}",
                      flush=True)

        fields = ("request_ms", "verify_ms", "rss_kib", "worker_peak_rss_kib", "matrix_bytes",
                  "arithmetic_bytes", "bundle_bytes", *stages)
        for variant in VARIANTS:
            samples = [r for r in rows if r["variant"] == variant]
            append_csv(args.output / "decoder_medians.csv", [{
                "model_width": width, "projection_width": model["output_width"], "rank": 2,
                "constraints": constraints, "variant": variant, "samples": len(samples),
                "startup_ms": startup_ms, "rss_ready_kib": rss_ready,
                **{field: statistics.median(row[field] for row in samples) for field in fields},
                "request_min_ms": min(row["request_ms"] for row in samples),
                "request_max_ms": max(row["request_ms"] for row in samples),
            }])


def main(args: argparse.Namespace) -> None:
    if platform.system() != "Linux":
        raise RuntimeError("RSS measurements require Linux")
    if not 1 <= args.samples <= 20 or args.threads < 1:
        raise ValueError("expected 1–20 measured requests and a positive thread count")
    args.output.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads)}
    for name in ("ZKFED_PROFILE_DECODER", "ZKFED_PROFILE_RSS", "ZKFED_DECODER_MATRIX"):
        env.pop(name, None)
    paths = {"matrixbench": args.matrixbench, "width3": args.narrow, "width8": args.wide,
             **{f"width{width}_{name}": keys / f"{name}.bin" for width, keys in
                ((3, args.narrow_keys), (8, args.wide_keys)) for name in ("circuit", "pk", "vk")}}
    hashes = {}
    for name, path in paths.items():
        with path.open("rb") as file:
            hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    metadata = {
        "kernel": platform.release(), "machine": platform.machine(), "cpu": cpu,
        "available_logical_cpus": len(os.sched_getaffinity(0)), "gomaxprocs": args.threads,
        "samples": args.samples, "warmups_per_variant": 1, "sha256": hashes,
    }
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    sizes = benchmark_matrix(args, env)
    with TemporaryDirectory(prefix="zkfed-decoder-width-") as directory:
        benchmark_decoders(args, Path(directory), env, sizes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("narrow", "wide", "narrow-keys", "wide-keys", "matrixbench", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
