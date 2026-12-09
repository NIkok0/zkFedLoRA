"""Verify a registered decoder step and reject a valid projection with forged G."""

import argparse
import json
import shutil
import struct
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .arithmetic import Matrix, StepConfig
from .layer import Adapter, low_rank_step
from .linked_smoke import flip
from .proof_smoke import run
from .statement import StepContext, _hash, describe_step

DECODER_PREFIX = b"zkfedlora/decoder-sgd/v1\x00"
STEP_PREFIX = b"zkfedlora/projection-sgd/v1\x00"


def matrix(flat: list[int], width: int) -> Matrix:
    return Matrix(tuple(tuple(flat[i:i + width]) for i in range(0, len(flat), width)))


def flatten(value: Matrix) -> list[int]:
    return [scalar for row in value.rows for scalar in row]


def altered_gradient(statement: bytes, witness: dict) -> tuple[bytes, dict]:
    start = len(DECODER_PREFIX) + len(STEP_PREFIX)
    context = StepContext(
        statement[start:start + 32],
        *struct.unpack_from("<QQQ", statement, start + 32),
        statement[start + 56:start + 88],
    )
    config = StepConfig()
    rank = len(witness["a"]) // 4
    base = matrix(witness["base"], 4)
    adapter = Adapter(matrix(witness["a"], 4), matrix(witness["b"], rank))
    x = matrix(witness["x"], 3)
    g = matrix(witness["g"], 4)
    salt = bytes.fromhex(witness["salt"])
    submit = Adapter(matrix(witness["final_a"], 4), matrix(witness["final_b"], rank))

    def statement_for(gradient: Matrix, updated: Adapter) -> bytes:
        step = describe_step(context, config, base, adapter, x, gradient, salt, updated)
        if rank != 1:
            encoded = struct.pack("<BBBQQ", config.fraction_bits, config.value_bits,
                                  config.accumulator_bits, config.learning_rate_q, rank)
            step = replace(step, config_digest=_hash(b"unit-scale-centered-sgd", encoded))
        return step.to_bytes()

    expected = statement_for(g, submit)
    if expected != statement[len(DECODER_PREFIX):-33]:
        raise RuntimeError("Go decoder fixture disagrees with the v1 statement encoding")
    if low_rank_step(config, base, adapter, x, g).result.updated != submit:
        raise RuntimeError("Go decoder fixture disagrees with the Python projection update")

    wrong_g = witness["g"].copy()
    wrong_g[0] += config.scale // 2
    changed = matrix(wrong_g, 4)
    result = low_rank_step(config, base, adapter, x, changed).result
    changed_witness = {
        **witness,
        "g": wrong_g,
        "y": flatten(result.values.forward),
        "grad_a": flatten(result.values.grad_a),
        "grad_b": flatten(result.values.grad_b),
        "grad_x": flatten(result.values.grad_x),
        "final_a": flatten(result.updated.a),
        "final_b": flatten(result.updated.b),
    }
    forged_step = statement_for(changed, result.updated)
    return DECODER_PREFIX + forged_step + statement[-33:], changed_witness


def main(executable: Path, keys: Path) -> None:
    executable, keys = executable.resolve(), keys.resolve()
    with TemporaryDirectory(prefix="zkfed-decoder-") as directory:
        root = Path(directory)
        fixture = root / "fixture"
        run(executable, root, "decoder-fixture", fixture, accept=True)
        statement, witness, membership = (fixture / name for name in ("statement.bin", "witness.json", "membership.json"))
        generated = root / "decoder.bin"
        run(executable, root, "prove-decoder", keys, statement, witness, membership, generated, accept=True)

        verifier = root / "verifier"
        verifier.mkdir()
        for source in (keys / "vk.bin", fixture / "plan.bin", statement, generated):
            shutil.copy2(source, verifier / source.name)
        verify = ("verify-decoder", "vk.bin", "plan.bin", "statement.bin", "decoder.bin")
        print(run(executable, verifier, *verify, accept=True).strip())

        original = statement.read_bytes()
        linked_statement = verifier / "statement.bin"
        body = len(DECODER_PREFIX) + len(STEP_PREFIX)
        for name, index in (
            ("root", -2), ("slot", -1), ("round", body + 32),
            ("frozen base", body + 88 + 32), ("initial adapter", body + 88 + 64),
        ):
            linked_statement.write_bytes(flip(original, index))
            run(executable, verifier, *verify, accept=False, diagnostic="authorized dataset, schedule, or model snapshot")
            print(f"Rejected an unauthorized {name}")
        linked_statement.write_bytes(original)

        membership_data = json.loads(membership.read_text())
        sibling = bytes.fromhex(membership_data["siblings"][0])
        membership_data["siblings"][0] = flip(sibling, -1).hex()
        wrong_membership = root / "bad-membership.json"
        wrong_membership.write_text(json.dumps(membership_data), encoding="utf-8")
        rejected = root / "rejected.bin"
        run(executable, root, "prove-decoder", keys, statement, witness, wrong_membership, rejected,
            accept=False, diagnostic="constraint")
        print("Rejected a wrong registered batch Merkle path")

        forged, changed = altered_gradient(original, json.loads(witness.read_text()))
        changed_statement, changed_witness = root / "forged-statement.bin", root / "forged-witness.json"
        changed_statement.write_bytes(forged)
        changed_witness.write_text(json.dumps(changed), encoding="utf-8")
        run(executable, root, "prove-decoder", keys, changed_statement, changed_witness, membership, rejected,
            accept=False, diagnostic="constraint")
        if rejected.exists():
            raise RuntimeError("a rejected decoder statement produced a bundle")
        print("Rejected altered G despite a recomputed LoRA update and statement digest")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("keys", type=Path)
    args = parser.parse_args()
    main(args.executable, args.keys)

