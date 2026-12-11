"""Measure rank scaling for fixed-base, width-64, eight-position decoder proofs."""

import argparse
import csv
import hashlib
import json
import os
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

from .decoder_bridge_bench import key_domain_cardinality, record_environment, run
from .decoder_rank_bench import verify_failure
from .decoder_sequence_bench import read_json
from .decoder_statement_bench import matching_training_fixture
from .phase5_bench import append_csv, profiled_child


MODES = ("plain-dense", "plain-low-rank", "linked-low-rank")
WIDTH = 64
POSITIONS = 8


def check_rank_controls(fixtures: dict[int, Path]) -> list[int]:
    common = fixtures[2]
    model = read_json(common, "model")
    token_window = read_json(common, "membership")["tokens"]
    if len(token_window) != POSITIONS + 1 or model.get("attention_exp_fraction_bits") != 44:
        raise RuntimeError("expected eight positions with fixed-point attention")
    initial = read_json(common, "witness")
    for rank, fixture in fixtures.items():
        witness = read_json(fixture, "witness")
        if (read_json(fixture, "model") != model or
                read_json(fixture, "membership")["tokens"] != token_window or
                any(witness[name] != initial[name] for name in ("base", "x"))):
            raise RuntimeError("rank variants use different frozen models or token inputs")
        if len(witness["a"]) != rank * WIDTH or len(witness["b"]) != WIDTH * rank:
            raise RuntimeError(f"fixture adapter disagrees with rank {rank}")
        shared_b = [value for row in range(WIDTH) for value in witness["b"][row * rank:row * rank + 2]]
        if witness["a"][:2 * WIDTH] != initial["a"] or shared_b != initial["b"]:
            raise RuntimeError("rank variants disagree on their first two adapter components")
    return token_window


def main(args: argparse.Namespace) -> None:
    args.output.mkdir()
    binaries = {2: args.rank2.resolve(), 4: args.rank4.resolve(), 8: args.rank8.resolve()}
    roots = {rank: (args.key_root / str(rank)).resolve() for rank in binaries}
    configs = {rank: {mode: (exe, roots[rank] / mode) for mode in MODES} for rank, exe in binaries.items()}
    prepare_env = {**os.environ, "GOMAXPROCS": str(args.threads)}
    with TemporaryDirectory(prefix="zkfed-decoder-fixed-rank-") as directory:
        work = Path(directory)
        fixtures = {}
        for rank, executable in binaries.items():
            lane_root = work / str(rank)
            lane_root.mkdir()
            fixtures[rank] = lane_root / "fixture"
            profiled_child([str(executable), "decoder-fixture", str(fixtures[rank])], prepare_env)
        tokens = check_rank_controls(fixtures)
        for rank, other in permutations(binaries, 2):
            fixture = fixtures[other]
            verify_failure([str(binaries[rank]), "verify-decoder", str(roots[rank] / "linked-low-rank" / "vk.bin"),
                            str(fixture / "plan.bin"), str(fixture / "statement.bin"), str(fixture / "missing.bin")],
                           prepare_env, "different arithmetic configuration")
        print("Rejected all six mismatched rank combinations", flush=True)

        for rank, executable in binaries.items():
            fixture = fixtures[rank]
            base_path = roots[rank] / "base.json"
            base_bytes = base_path.read_bytes()
            if json.loads(base_bytes) != read_json(fixture, "witness")["base"]:
                raise RuntimeError(f"rank {rank} fixture has the wrong frozen base")
            lane = argparse.Namespace(output=args.output / f"rank{rank}", threads=args.threads, blocks=args.blocks)
            keys = configs[rank]
            env = record_environment(lane, keys, {"binary": executable}, token_window=tokens,
                                     positions=POSITIONS, rank=rank, model_width=WIDTH,
                                     fixed_base_file_sha256=hashlib.sha256(base_bytes).hexdigest(),
                                     normalized_fixture_sha256=matching_training_fixture((fixture,)))
            print(f"Benchmarking fixed-base rank {rank}", flush=True)
            run(lane, fixture.parent, keys, env, fixtures=dict.fromkeys(keys, fixture),
                fixed_bases=dict.fromkeys(keys, base_path), expected_rank=rank,
                compared=("plain-low-rank", "linked-low-rank"), width=WIDTH)
            with (lane.output / "proof_medians.csv").open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            append_csv(args.output / "ranks.csv", [{
                "rank": rank, "fft_domain_cardinality": key_domain_cardinality(keys[row["mode"]][1] / "pk.bin"), **row,
            } for row in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rank2", "rank4", "rank8", "key-root", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
