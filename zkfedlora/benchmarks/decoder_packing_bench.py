"""Compare packed and unpacked Poseidon2 statements on identical training data."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .decoder_bridge_bench import record_environment, run
from .decoder_statement_bench import matching_training_fixture
from .phase5_bench import profiled_child


def main(args: argparse.Namespace) -> None:
    unpacked, packed = args.unpacked.resolve(), args.packed.resolve()
    configs = {
        "unpacked-bridge": (unpacked, args.unpacked_linked_keys.resolve()),
        "packed-bridge": (packed, args.packed_linked_keys.resolve()),
        "plain-unpacked": (unpacked, args.unpacked_plain_keys.resolve()),
        "plain-packed": (packed, args.packed_plain_keys.resolve()),
    }
    with TemporaryDirectory(prefix="zkfed-decoder-packing-") as directory:
        work = Path(directory)
        old, new = work / "unpacked", work / "packed"
        fixture_env = {**os.environ, "GOMAXPROCS": str(args.threads)}
        profiled_child([str(unpacked), "decoder-fixture", str(old)], fixture_env)
        profiled_child([str(packed), "decoder-fixture", str(new)], fixture_env)
        digest = matching_training_fixture((old, new))
        env = record_environment(args, configs, {"unpacked_binary": unpacked, "packed_binary": packed},
                                 normalized_fixture_sha256=digest)
        fixtures = {"unpacked-bridge": old, "plain-unpacked": old, "packed-bridge": new, "plain-packed": new}
        run(args, work, configs, env, fixtures=fixtures, compared=("unpacked-bridge", "packed-bridge"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("unpacked", "packed", "unpacked-linked-keys", "packed-linked-keys",
                     "unpacked-plain-keys", "packed-plain-keys", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
