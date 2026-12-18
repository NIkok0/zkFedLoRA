"""Measure fixed-base, eight-position decoder proofs at widths 32 and 64."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .decoder_bridge_bench import key_domain_cardinality, record_environment, run
from .decoder_rank_bench import verify_failure
from .decoder_sequence_bench import read_json
from .decoder_statement_bench import matching_training_fixture
from .phase5_bench import append_csv, profiled_child


MODES = ("plain-dense", "plain-low-rank", "linked-low-rank")
POSITIONS = 8
RANK = 2


def shapes(width: int, hidden: int, vocab: int) -> dict[str, tuple[int, int]]:
    return {
        "embeddings": (vocab, width), "position": (POSITIONS, width),
        "output_projection": (width, width), "up": (width, hidden),
        "down": (hidden, width), "head": (width, vocab),
        "base": (width, width), "a": (RANK, width), "b": (width, RANK),
    }


def check_width_controls(fixtures: dict[int, Path]) -> list[int]:
    parameters = {}
    windows = {}
    for width, fixture in fixtures.items():
        model = read_json(fixture, "model")
        if (model["input_width"], model["output_width"], model["attention_exp_fraction_bits"]) != (width, width, 44):
            raise RuntimeError("expected the fixed-point attention decoder at the requested width")
        witness = read_json(fixture, "witness")
        parameters[width] = (model["hidden_width"], model["vocab"],
                             {**model, **{name: witness[name] for name in ("base", "a", "b")}})
        windows[width] = read_json(fixture, "membership")["tokens"]
    small, large = 32, 64
    hidden, vocab, original = parameters[small]
    wide_hidden, wide_vocab, widened = parameters[large]
    if (hidden, vocab) != (wide_hidden, wide_vocab) or windows[small] != windows[large]:
        raise RuntimeError("the width variants disagree on the attention layout or token window")
    if len(windows[small]) != POSITIONS + 1:
        raise RuntimeError("expected eight decoder positions and a nine-token window")
    dimensions = shapes(large, hidden, vocab)
    for name, (rows, cols) in shapes(small, hidden, vocab).items():
        wide_rows, wide_cols = dimensions[name]
        if len(widened[name]) != wide_rows * wide_cols:
            raise RuntimeError(f"unexpected widened shape for {name}")
        prefix = [value for row in range(rows) for value in widened[name][row * wide_cols:row * wide_cols + cols]]
        if prefix != original[name]:
            raise RuntimeError(f"the width variants disagree on shared coordinates of {name}")
    return windows[small]


def main(args: argparse.Namespace) -> None:
    args.output.mkdir()
    binaries = {32: args.width32.resolve(), 64: args.width64.resolve()}
    roots = {width: (args.key_root / str(width)).resolve() for width in binaries}
    configs = {width: {mode: (exe, roots[width] / mode) for mode in MODES} for width, exe in binaries.items()}
    prepare_env = {**os.environ, "GOMAXPROCS": str(args.threads)}
    with TemporaryDirectory(prefix="zkfed-decoder-fixed-width-") as directory:
        work = Path(directory)
        fixtures = {}
        for width, executable in binaries.items():
            lane_root = work / str(width)
            lane_root.mkdir()
            fixtures[width] = lane_root / "fixture"
            profiled_child([str(executable), "decoder-fixture", str(fixtures[width])], prepare_env)
        tokens = check_width_controls(fixtures)
        for width, other in ((32, 64), (64, 32)):
            fixture = fixtures[other]
            verify_failure([str(binaries[width]), "verify-decoder", str(roots[width] / "linked-low-rank" / "vk.bin"),
                            str(fixture / "plan.bin"), str(fixture / "statement.bin"), str(fixture / "missing.bin")],
                           prepare_env, "different arithmetic configuration")
        print("Rejected width-mismatched statements in both directions", flush=True)

        for width, executable in binaries.items():
            fixture = fixtures[width]
            base_path = roots[width] / "base.json"
            base_bytes = base_path.read_bytes()
            if json.loads(base_bytes) != read_json(fixture, "witness")["base"]:
                raise RuntimeError(f"width {width} fixture has the wrong frozen base")
            lane = argparse.Namespace(output=args.output / f"width{width}", threads=args.threads, blocks=args.blocks)
            keys = configs[width]
            env = record_environment(lane, keys, {"binary": executable}, token_window=tokens, positions=POSITIONS,
                                     fixed_base_file_sha256=hashlib.sha256(base_bytes).hexdigest(),
                                     normalized_fixture_sha256=matching_training_fixture((fixture,)))
            print(f"Benchmarking frozen width {width}", flush=True)
            run(lane, fixture.parent, keys, env, fixtures=dict.fromkeys(keys, fixture),
                fixed_bases=dict.fromkeys(keys, base_path), compared=("plain-low-rank", "linked-low-rank"), width=width)
            with (lane.output / "proof_medians.csv").open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            append_csv(args.output / "scaling.csv", [{
                "model_width": width, "fft_domain_cardinality": key_domain_cardinality(keys[row["mode"]][1] / "pk.bin"),
                **row,
            } for row in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("width32", "width64", "key-root", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
