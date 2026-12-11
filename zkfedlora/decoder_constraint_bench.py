"""Compile decoder prefixes and attribute the final R1CS count to their stages."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

from .phase5_bench import append_csv, profiled_child


MODES = ("plain-low-rank", "plain-dense", "linked")
CSV_FIELDS = ("model_width", "projection_width", "rank", "mode", "stage", "constraints", "cumulative")
BRIDGE_STAGES = {"trace_hash_and_batch", "mask_hash", "bridge_response"}


def profile(executable: Path, width: int, mode: str, env: dict[str, str], fixed_base: Path | None = None, *,
            expected_rank: int = 2) -> list[dict]:
    command = [str(executable.resolve()), "profile-decoder-constraints", mode]
    if fixed_base is not None:
        command.append(str(fixed_base.resolve()))
    output, _, _ = profiled_child(command, env)
    previous = 0
    rows = []
    for line in output.splitlines():
        if not line.startswith("CONSTRAINTS,"):
            continue
        row = dict(zip(CSV_FIELDS, line.split(",")[1:], strict=True))
        for field in ("model_width", "projection_width", "rank", "constraints", "cumulative"):
            row[field] = int(row[field])
        if ((row["model_width"], row["projection_width"], row["rank"], row["mode"])
                != (width, max(4, width), expected_rank, mode)):
            raise RuntimeError("profile executable reported a different architecture")
        if row["constraints"] < 0 or previous + row["constraints"] != row["cumulative"]:
            raise RuntimeError("inconsistent prefix constraint count")
        rows.append(row)
        previous = row["cumulative"]
    expected_stages = 8 if mode == "linked" else 5
    if (len(rows) != expected_stages or len({row["stage"] for row in rows}) != expected_stages
            or rows[-1]["stage"] != "decoder_training"):
        raise RuntimeError(f"incomplete constraint profile for width {width} {mode}")
    return rows


def prior_baselines(path: Path) -> dict[str, int]:
    with path.open(encoding="utf-8") as file:
        return {row["mode"].removesuffix("-low-rank-batched"): int(row["constraints"])
                for row in csv.DictReader(file)}


def main(args: argparse.Namespace) -> None:
    if args.threads < 1:
        raise ValueError("thread count must be positive")
    args.output.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads)}
    artifacts = {"width3": args.narrow, "width8": args.wide}
    hashes = {}
    for label, executable in artifacts.items():
        with executable.open("rb") as file:
            hashes[label] = hashlib.file_digest(file, "sha256").hexdigest()
    reference = prior_baselines(args.width8_reference) if args.width8_reference else {}
    metadata = {"gomaxprocs": args.threads, "sha256": hashes, "width8_reference_counts": reference}
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    for width, executable in ((3, args.narrow), (8, args.wide)):
        for mode in MODES:
            rows = profile(executable, width, mode, env)
            total = rows[-1]["cumulative"]
            if width == 8 and reference and reference[mode] != total:
                raise RuntimeError(f"width-eight {mode} disagrees with the verified proof benchmark")
            stages = {row["stage"]: row["constraints"] for row in rows}
            append_csv(args.output / "stages.csv", [{**row, "share_pct": 100 * row["constraints"] / total}
                                                   for row in rows])
            append_csv(args.output / "totals.csv", [{
                "model_width": width, "mode": mode, "constraints": total,
                "projection_products": stages["projection_products"],
                "q16_rescale_and_sgd": stages["q16_rescale_and_sgd"],
                "statement_hash_and_encoding": stages["statement_hash_and_encoding"],
                "bridge": sum(stages.get(name, 0) for name in BRIDGE_STAGES),
                "merkle_membership": stages["merkle_membership"], "decoder_training": stages["decoder_training"],
            }])
            print(f"Profiled width {width}, {mode}: {total} constraints", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("narrow", "wide", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--width8-reference", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
