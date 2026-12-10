"""Compare complete packed-statement proofs as decoder width grows."""

import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .decoder_bridge_bench import key_domain_cardinality, record_environment, run
from .decoder_statement_bench import matching_training_fixture
from .phase5_bench import append_csv, profiled_child


def main(args: argparse.Namespace) -> None:
    args.output.mkdir()
    binaries = {8: args.width8.resolve(), 16: args.width16.resolve(), 32: args.width32.resolve()}
    prepare_env = {**os.environ, "GOMAXPROCS": str(args.threads)}
    fixed_tokens = None
    with TemporaryDirectory(prefix="zkfed-decoder-scaling-") as directory:
        root = Path(directory)
        for width, executable in binaries.items():
            work = root / str(width)
            work.mkdir()
            fixture = work / "fixture"
            profiled_child([str(executable), "decoder-fixture", str(fixture)], prepare_env)
            tokens = json.loads((fixture / "membership.json").read_text(encoding="utf-8"))["tokens"]
            if fixed_tokens is None:
                fixed_tokens = tokens
            if fixed_tokens != tokens:
                raise RuntimeError("width variants use different token windows")

            lane = argparse.Namespace(output=args.output / f"width{width}", threads=args.threads, blocks=args.blocks)
            configs = {mode: (executable, (args.key_root / str(width) / mode).resolve())
                       for mode in ("plain-dense", "plain-low-rank", "linked-low-rank")}
            env = record_environment(lane, configs, {"binary": executable}, token_window=tokens,
                                     normalized_fixture_sha256=matching_training_fixture((fixture,)))
            run(lane, work, configs, env, fixtures=dict.fromkeys(configs, fixture),
                compared=("plain-low-rank", "linked-low-rank"), width=width)
            with (lane.output / "proof_medians.csv").open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            append_csv(args.output / "scaling.csv", [{
                "model_width": width, "fft_domain_cardinality": key_domain_cardinality(configs[row["mode"]][1] / "pk.bin"),
                **row,
            } for row in rows])
            print(f"Completed width {width}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("width8", "width16", "width32", "key-root", "output"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
