"""Compare fixed-base decoder proofs with two bridge hash encodings."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .decoder_bridge_bench import record_environment, run
from .decoder_statement_bench import matching_training_fixture
from .phase5_bench import profiled_child


def main(args: argparse.Namespace) -> None:
    binaries = {"merkle-damgard": args.original.resolve(), "sponge": args.sponge.resolve()}
    configs = {"merkle-damgard": (binaries["merkle-damgard"], args.original_keys.resolve()),
               "sponge": (binaries["sponge"], args.sponge_keys.resolve())}
    base = args.base.resolve()
    with TemporaryDirectory(prefix="zkfed-decoder-bridge-sponge-") as directory:
        work = Path(directory)
        fixture = work / "fixture"
        env = {**os.environ, "GOMAXPROCS": str(args.threads)}
        profiled_child([str(binaries["merkle-damgard"]), "decoder-fixture", str(fixture)], env)
        tokens = json.loads((fixture / "membership.json").read_text(encoding="utf-8"))["tokens"]
        witness = json.loads((fixture / "witness.json").read_text(encoding="utf-8"))
        raw = base.read_bytes()
        if len(tokens) != 9 or json.loads(raw) != witness["base"]:
            raise RuntimeError("expected an eight-position witness for the frozen base")
        env = record_environment(args, configs, binaries, positions=8, token_window=tokens,
                                 fixed_base_file_sha256=hashlib.sha256(raw).hexdigest(),
                                 normalized_fixture_sha256=matching_training_fixture((fixture,)),
                                 sponge_parameters={"width": 4, "rate": 3, "full_rounds": 8, "partial_rounds": 56})
        run(args, work, configs, env, fixtures=dict.fromkeys(configs, fixture),
            fixed_bases=dict.fromkeys(configs, base), compared=("merkle-damgard", "sponge"), width=32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "sponge", "original-keys", "sponge-keys", "base", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
