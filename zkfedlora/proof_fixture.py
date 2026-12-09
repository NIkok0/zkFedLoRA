"""Export a public synthetic projection and its separate private witness."""

import argparse
import json
from pathlib import Path

from .__main__ import synthetic_inputs
from .arithmetic import Matrix
from .layer import low_rank_step
from .statement import describe_step


def flatten(matrix: Matrix) -> list[int]:
    return [value for row in matrix.rows for value in row]


def write_fixture(output: Path) -> str:
    config, base, adapter, x, g, context, salt = synthetic_inputs()
    result = low_rank_step(config, base, adapter, x, g).result
    statement = describe_step(context, config, base, adapter, x, g, salt, result.updated)
    tensors = {
        "base": base, "a": adapter.a, "b": adapter.b, "x": x, "g": g,
        "y": result.values.forward, "grad_a": result.values.grad_a,
        "grad_b": result.values.grad_b, "grad_x": result.values.grad_x,
        "final_a": result.updated.a, "final_b": result.updated.b,
    }
    private = {"salt": salt.hex(), **{name: flatten(matrix) for name, matrix in tensors.items()}}
    output.mkdir(mode=0o700)
    (output / "statement.bin").write_bytes(statement.to_bytes())
    (output / "witness.json").write_text(json.dumps(private), encoding="utf-8")
    return statement.digest().hex()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the files")
    print(write_fixture(parser.parse_args().output))
