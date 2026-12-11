"""Measure complete decoder proofs as sequence length grows."""

import argparse
import csv
import json
import os
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

from .decoder_bridge_bench import key_domain_cardinality, record_environment, run
from .decoder_rank_bench import verify_failure
from .decoder_statement_bench import matching_training_fixture
from .phase5_bench import append_csv, profiled_child


MODES = ("plain-dense", "plain-low-rank", "linked-low-rank")
WIDTH = 32


def read_json(fixture: Path, name: str) -> dict:
    return json.loads((fixture / f"{name}.json").read_text(encoding="utf-8"))


def check_controls(fixtures: dict[int, Path]) -> dict[int, list[int]]:
    windows = {}
    shortest = min(fixtures)
    short_model = read_json(fixtures[shortest], "model")
    short_input = read_json(fixtures[shortest], "witness")
    shared = shortest * WIDTH
    for positions, fixture in fixtures.items():
        tokens = read_json(fixture, "membership")["tokens"]
        model = read_json(fixture, "model")
        witness = read_json(fixture, "witness")
        if len(tokens) != positions + 1 or len(model["position"]) != positions * WIDTH:
            raise RuntimeError(f"fixture must contain {positions} input and target positions")
        if any(model[name] != value for name, value in short_model.items() if name != "position"):
            raise RuntimeError("the sequence variants use different frozen weights")
        if (model["position"][:shared] != short_model["position"]
                or any(witness[name] != short_input[name] for name in ("base", "a", "b"))
                or any(witness[name][:shared] != short_input[name] for name in ("x", "y"))):
            raise RuntimeError("the sequence variants disagree on the initial model or shared prefix")
        windows[positions] = tokens
    if any(tokens[:shortest + 1] != windows[shortest] for tokens in windows.values()):
        raise RuntimeError("the longer fixture does not extend the shorter token window")
    return windows


def main(args: argparse.Namespace) -> None:
    args.output.mkdir()
    binaries = {positions: exe.resolve() for positions, exe in (
        (2, args.sequence2), (4, args.sequence4), (8, args.sequence8),
    ) if exe is not None}
    configs = {positions: {mode: (exe, (args.key_root / str(positions) / mode).resolve()) for mode in MODES}
               for positions, exe in binaries.items()}
    prepare_env = {**os.environ, "GOMAXPROCS": str(args.threads)}
    with TemporaryDirectory(prefix="zkfed-decoder-sequence-") as directory:
        root = Path(directory)
        fixtures = {}
        for positions, executable in binaries.items():
            work = root / str(positions)
            work.mkdir()
            fixtures[positions] = work / "fixture"
            profiled_child([str(executable), "decoder-fixture", str(fixtures[positions])], prepare_env)
        windows = check_controls(fixtures)
        for positions, other in permutations(binaries, 2):
            fixture = fixtures[other]
            verify_failure([str(binaries[positions]), "verify-decoder",
                            str(configs[positions]["linked-low-rank"][1] / "vk.bin"),
                            str(fixture / "plan.bin"), str(fixture / "statement.bin"), str(fixture / "missing.bin")],
                           prepare_env, "different arithmetic configuration")
        print("Rejected cross-length statements in both directions", flush=True)

        for positions, executable in binaries.items():
            lane = argparse.Namespace(output=args.output / f"positions{positions}", threads=args.threads,
                                      blocks=args.blocks)
            fixture = fixtures[positions]
            keys = configs[positions]
            model = read_json(fixture, "model")
            env = record_environment(lane, keys, {"binary": executable}, token_window=windows[positions],
                                     attention_exp_fraction_bits=model.get("attention_exp_fraction_bits"),
                                     positions=positions, normalized_fixture_sha256=matching_training_fixture((fixture,)))
            print(f"Benchmarking {positions} decoder positions", flush=True)
            run(lane, fixture.parent, keys, env, fixtures=dict.fromkeys(keys, fixture),
                compared=("plain-low-rank", "linked-low-rank"), width=WIDTH)
            with (lane.output / "proof_medians.csv").open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            append_csv(args.output / "sequence.csv", [{
                "positions": positions, "model_width": WIDTH,
                "fft_domain_cardinality": key_domain_cardinality(keys[row["mode"]][1] / "pk.bin"), **row,
            } for row in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("sequence4", "key-root", "output"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    parser.add_argument("--sequence2", type=Path)
    parser.add_argument("--sequence8", type=Path)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.sequence2 is None and args.sequence8 is None:
        parser.error("provide --sequence2, --sequence8, or both")
    main(args)
