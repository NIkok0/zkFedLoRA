"""Benchmark variable and circuit-fixed base weights for the eight-position decoder."""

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
    executable = args.executable.resolve()
    fixed_base = args.base.resolve()
    modes = ("plain-dense", "plain-low-rank", "linked-low-rank")
    configs = {f"{mode}-{policy}": (executable, (keys / mode).resolve())
               for policy, keys in (("variable", args.variable_keys), ("fixed", args.fixed_keys))
               for mode in modes}
    fixed_bases = {f"{mode}-fixed": fixed_base for mode in modes}
    with TemporaryDirectory(prefix="zkfed-decoder-fixed-base-") as directory:
        work = Path(directory)
        fixture = work / "fixture"
        env = {**os.environ, "GOMAXPROCS": str(args.threads)}
        profiled_child([str(executable), "decoder-fixture", str(fixture)], env)
        tokens = json.loads((fixture / "membership.json").read_text(encoding="utf-8"))["tokens"]
        witness = json.loads((fixture / "witness.json").read_text(encoding="utf-8"))
        base_bytes = fixed_base.read_bytes()
        if len(tokens) != 9 or json.loads(base_bytes) != witness["base"]:
            raise RuntimeError("expected an eight-position witness for the frozen base")
        env = record_environment(args, configs, {"binary": executable}, positions=8, token_window=tokens,
                                 fixed_base_file_sha256=hashlib.sha256(base_bytes).hexdigest(),
                                 normalized_fixture_sha256=matching_training_fixture((fixture,)))
        run(args, work, configs, env, fixtures=dict.fromkeys(configs, fixture), fixed_bases=fixed_bases,
            cross_proof_diagnostic="invalid decoder training proof",
            compared=("linked-low-rank-variable", "linked-low-rank-fixed"), width=32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("executable", "variable-keys", "fixed-keys", "base", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
