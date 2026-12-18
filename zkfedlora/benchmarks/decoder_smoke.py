"""Verify a registered decoder step and reject a valid projection with forged G."""

import argparse
import json
import math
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


def check_training_reference(fixture: Path) -> None:
    """Rebuild the fixed decoder and LoRA update from the exported fixture weights."""
    model = json.loads((fixture / "model.json").read_text(encoding="utf-8"))
    witness = json.loads((fixture / "witness.json").read_text(encoding="utf-8"))
    tokens = json.loads((fixture / "membership.json").read_text(encoding="utf-8"))["tokens"]
    config = StepConfig()
    width, value_width, hidden_width, vocab = (model[name] for name in
                                                ("input_width", "output_width", "hidden_width", "vocab"))
    embeddings = matrix(model["embeddings"], width)
    positions = matrix(model["position"], width)
    x = Matrix(tuple(embeddings.rows[token] for token in tokens[:-1])).add(positions)
    base = matrix(witness["base"], value_width)
    a = matrix(witness["a"], value_width)
    adapter = Adapter(a, matrix(witness["b"], a.shape[0]))
    effective = base.map(lambda value: value * config.scale).add(adapter.b.matmul(adapter.a))
    y = config.rescale(x.matmul(effective), config.scale**2)

    def product(left: Matrix, right: Matrix) -> Matrix:
        return config.rescale(left.matmul(right), config.scale)

    causal_rows = []
    exp_bits = model.get("attention_exp_fraction_bits")
    for position, query in enumerate(x.rows):
        exps = [
            math.exp(sum(q * k for q, k in zip(query[:2], key[:2], strict=True)) / (config.scale**2 * math.sqrt(2)))
            for key in x.rows[:position + 1]
        ]
        if exp_bits is None:
            total = sum(exps)
            weights = [math.floor(config.scale * value / total + 0.5) for value in exps[:-1]]
        else:
            scores = [math.floor(value * (1 << exp_bits) + 0.5) for value in exps]
            normalizer = sum(scores)
            weights = [(2 * config.scale * value + normalizer) // (2 * normalizer) for value in scores[:-1]]
        weights.append(config.scale - sum(weights))
        causal_rows.append(tuple(weights + [0] * (len(x.rows) - len(weights))))
    attention = Matrix(tuple(causal_rows))
    output = matrix(model["output_projection"], width)
    up = matrix(model["up"], hidden_width)
    down = matrix(model["down"], width)
    head = matrix(model["head"], vocab)
    residual = x.add(product(product(attention, y), output))
    hidden = product(residual, up)
    logits = product(residual.add(product(hidden.map(lambda value: max(value, 0)), down)), head)
    errors = Matrix(tuple(tuple(value - config.scale * (j == token) for j, value in enumerate(row))
                          for row, token in zip(logits.rows, tokens[1:], strict=True)))
    output_gradient = product(errors, head.transpose())
    hidden_gradient = product(output_gradient, down.transpose())
    gated = Matrix(tuple(tuple(value if activation > 0 else 0 for value, activation in zip(row, gates, strict=True))
                         for row, gates in zip(hidden_gradient.rows, hidden.rows, strict=True)))
    residual_gradient = output_gradient.add(product(gated, up.transpose()))
    g = product(attention.transpose(), product(residual_gradient, output.transpose()))
    result = low_rank_step(config, base, adapter, x, g).result
    expected = {
        "x": x, "y": y, "g": g, "grad_a": result.values.grad_a, "grad_b": result.values.grad_b,
        "grad_x": result.values.grad_x, "final_a": result.updated.a, "final_b": result.updated.b,
    }
    for name, value in expected.items():
        if witness[name] != flatten(value):
            raise RuntimeError(f"decoder fixture disagrees with the Python reference on {name}")


def altered_gradient(statement: bytes, witness: dict) -> tuple[bytes, dict]:
    start = len(DECODER_PREFIX) + len(STEP_PREFIX)
    context = StepContext(
        statement[start:start + 32],
        *struct.unpack_from("<QQQ", statement, start + 32),
        statement[start + 56:start + 88],
    )
    config = StepConfig()
    input_width, output_width = len(witness["x"]) // 2, len(witness["g"]) // 2
    rank = len(witness["a"]) // output_width
    base = matrix(witness["base"], output_width)
    adapter = Adapter(matrix(witness["a"], output_width), matrix(witness["b"], rank))
    x = matrix(witness["x"], input_width)
    g = matrix(witness["g"], output_width)
    salt = bytes.fromhex(witness["salt"])
    submit = Adapter(matrix(witness["final_a"], output_width), matrix(witness["final_b"], rank))

    def statement_for(gradient: Matrix, updated: Adapter) -> bytes:
        step = describe_step(context, config, base, adapter, x, gradient, salt, updated)
        wide = (input_width, output_width) != (3, 4)
        if rank != 1 or wide:
            encoded = struct.pack("<BBBQQ", config.fraction_bits, config.value_bits,
                                  config.accumulator_bits, config.learning_rate_q, rank)
            if wide:
                encoded += struct.pack("<QQ", input_width, output_width)
            step = replace(step, config_digest=_hash(b"unit-scale-centered-sgd", encoded))
        return step.to_bytes()

    expected = statement_for(g, submit)
    if expected != statement[len(DECODER_PREFIX):-33]:
        raise RuntimeError("Go decoder fixture disagrees with the v1 statement encoding")
    if low_rank_step(config, base, adapter, x, g).result.updated != submit:
        raise RuntimeError("Go decoder fixture disagrees with the Python projection update")

    wrong_g = witness["g"].copy()
    wrong_g[0] += config.scale // 2
    changed = matrix(wrong_g, output_width)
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
        if (fixture / "model.json").exists():
            check_training_reference(fixture)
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

