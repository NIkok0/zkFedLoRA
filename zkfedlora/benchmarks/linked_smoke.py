"""Run linked proofs with an independent verifier and targeted mutations."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .__main__ import synthetic_inputs
from .arithmetic import Matrix
from .layer import Adapter
from .proof_fixture import write_fixture
from .proof_smoke import run
from .statement import describe_step


def flip(data: bytes, index: int) -> bytes:
    changed = bytearray(data)
    changed[index] ^= 1
    return bytes(changed)


def main(executable: Path, keys: Path) -> None:
    executable, keys = executable.resolve(), keys.resolve()
    with TemporaryDirectory(prefix="zkfed-linked-") as directory:
        work = Path(directory)
        fixture = work / "fixture"
        digest = write_fixture(fixture)
        statement, witness = fixture / "statement.bin", fixture / "witness.json"
        proof = work / "linked.bin"
        run(executable, work, "prove-linked", keys, statement, witness, proof, accept=True)

        independent = work / "verifier"
        independent.mkdir()
        for source in (keys / "vk.bin", statement, proof):
            shutil.copy2(source, independent / source.name)
        verify = ("verify-linked", "vk.bin", "statement.bin", "linked.bin")
        result = run(executable, independent, *verify, accept=True)
        if f"ACCEPT LINKED {digest}" not in result:
            raise RuntimeError("wrong statement accepted")
        print(result.strip())

        linked_statement = independent / "statement.bin"
        original_statement = statement.read_bytes()
        round_offset = len(b"zkfedlora/projection-sgd/v1\0") + 32
        for name, offset in (("round", round_offset), ("final adapter", -32)):
            linked_statement.write_bytes(flip(original_statement, offset))
            run(executable, independent, *verify, accept=False, diagnostic="invalid linked tensor opening")
            print(f"Rejected changed {name}")
        linked_statement.write_bytes(original_statement)

        raw = proof.read_bytes()
        words = 32
        first_scalar = len(b"ZTL1") + 11 * words
        header_size = first_scalar + 11 * words + 8
        matrix_bytes = int.from_bytes(raw[header_size - 8:header_size - 4], "big")
        variants = (
            ("trace digest", flip(raw, first_scalar + words - 1), "invalid linked tensor opening"),
            ("mask digest", flip(raw, first_scalar + 2 * words - 1), "invalid linked tensor opening"),
            ("masked response", flip(raw, header_size - 9), "invalid linked tensor opening"),
            ("matrix proof", flip(raw, header_size + matrix_bytes - 1), "invalid LoRA matrix proof"),
            ("arithmetic proof", flip(raw, -1), "invalid linked Q16 proof"),
            ("truncated frame", raw[:-1], "invalid linked proof lengths"),
            ("extended frame", raw + b"\x00", "invalid linked proof lengths"),
        )
        for name, changed, diagnostic in variants:
            (independent / "linked.bin").write_bytes(changed)
            run(executable, independent, *verify, accept=False, diagnostic=diagnostic)
            print(f"Rejected changed {name}")

        wrong = json.loads(witness.read_text())
        wrong["final_a"][0] += 1
        wrong_adapter = Adapter(
            Matrix((tuple(wrong["final_a"]),)),
            Matrix(tuple((value,) for value in wrong["final_b"])),
        )
        config, base, initial, x, g, context, salt = synthetic_inputs()
        forged_statement = work / "changed-statement.bin"
        forged_statement.write_bytes(
            describe_step(context, config, base, initial, x, g, salt, wrong_adapter).to_bytes()
        )
        forged_witness = work / "changed-witness.json"
        forged_witness.write_text(json.dumps(wrong), encoding="utf-8")
        bad = work / "bad.bin"
        run(executable, work, "prove-linked", keys, forged_statement, forged_witness, bad,
            accept=False, diagnostic="constraint")
        if bad.exists():
            raise RuntimeError("an invalid SGD step produced a bundle")
        print("Rejected an incorrect SGD result with a freshly computed statement digest")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("keys", type=Path)
    args = parser.parse_args()
    main(args.executable, args.keys)

