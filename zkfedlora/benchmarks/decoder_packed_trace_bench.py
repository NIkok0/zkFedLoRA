"""Compare two linked trace encodings on the same four-position decoder witness."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .decoder_bridge_bench import record_environment, run
from .decoder_statement_bench import matching_training_fixture
from .phase5_bench import profiled_child


def main(args: argparse.Namespace) -> None:
    binaries = {"scalar-trace": args.scalar.resolve(), "packed-trace": args.packed.resolve()}
    configs = {
        "scalar-trace": (binaries["scalar-trace"], args.scalar_keys.resolve()),
        "packed-trace": (binaries["packed-trace"], args.packed_keys.resolve()),
    }
    with TemporaryDirectory(prefix="zkfed-packed-trace-") as directory:
        work = Path(directory)
        fixture = work / "fixture"
        prepare_env = {**os.environ, "GOMAXPROCS": str(args.threads)}
        profiled_child([str(binaries["scalar-trace"]), "decoder-fixture", str(fixture)], prepare_env)
        tokens = json.loads((fixture / "membership.json").read_text(encoding="utf-8"))["tokens"]
        if len(tokens) != 5:
            raise RuntimeError("expected four input/label positions and a five-token window")
        env = record_environment(args, configs, binaries, positions=4, token_window=tokens,
                                 normalized_fixture_sha256=matching_training_fixture((fixture,)))
        run(args, work, configs, env, fixtures=dict.fromkeys(configs, fixture),
            compared=("scalar-trace", "packed-trace"), width=32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("scalar", "packed", "scalar-keys", "packed-keys", "output"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
