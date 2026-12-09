"""End-to-end tests for proof generation and independent verification."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .__main__ import synthetic_inputs
from .arithmetic import Matrix
from .layer import Adapter
from .proof_fixture import write_fixture
from .statement import describe_step


def run(
    executable: Path, directory: Path, *arguments: Path | str,
    accept: bool, diagnostic: str | None = None,
) -> str:
    result = subprocess.run(
        [str(executable), *map(str, arguments)], cwd=directory,
        text=True, capture_output=True, timeout=180,
    )
    if (result.returncode == 0) != accept or (diagnostic is not None and diagnostic not in result.stderr):
        raise RuntimeError(f"{arguments} returned {result.returncode}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def main(executable: Path, keys: Path) -> None:
    executable, keys = executable.resolve(), keys.resolve()
    with TemporaryDirectory(prefix="zkfed-proof-") as temp:
        work = Path(temp)
        fixture = work / "fixture"
        expected = write_fixture(fixture)
        statement, witness = fixture / "statement.bin", fixture / "witness.json"
        generated = work / "proof.bin"
        run(executable, work, "prove", keys, statement, witness, generated, accept=True)

        independent = work / "verifier"
        independent.mkdir()
        for source in (keys / "vk.bin", statement, generated):
            shutil.copy2(source, independent / source.name)
        verify_args = ("verify", "vk.bin", "statement.bin", "proof.bin")
        output = run(executable, independent, *verify_args, accept=True)
        if f"ACCEPT {expected}" not in output:
            raise RuntimeError("the verifier produced an unexpected statement digest")
        print(f"Independent verification accepted {expected}, {generated.stat().st_size} proof bytes")

        clean_statement = statement.read_bytes()
        changed_statement = independent / "statement.bin"
        prefix_size = len(b"zkfedlora/projection-sgd/v1\0")
        offsets = {
            "round": prefix_size + 32,
            "parent": prefix_size + 56,
            "configuration": -160,
            "initial adapter": -96,
            "input commitment": -64,
            "final adapter": -32,
        }
        for scope, offset in offsets.items():
            modified = bytearray(clean_statement)
            modified[offset] ^= 1
            changed_statement.write_bytes(modified)
            run(executable, independent, *verify_args, accept=False)
            print(f"Rejected modified {scope}")
        changed_statement.write_bytes(clean_statement)

        proof_file = independent / "proof.bin"
        clean_proof = generated.read_bytes()
        malformed = bytearray(clean_proof)
        malformed[128:132] = b"\xff" * 4
        for tampered in (clean_proof[:-1], clean_proof + b"\0", bytes(malformed)):
            proof_file.write_bytes(tampered)
            run(executable, independent, *verify_args, accept=False)
        print("Rejected truncated, extended and invalid commitment-count proofs")

        original_private = json.loads(witness.read_text())
        bad_witness = work / "bad-witness.json"
        for name in ("y", "grad_a", "grad_b", "grad_x"):
            mutated = json.loads(witness.read_text())
            mutated[name][0] += 1
            bad_witness.write_text(json.dumps(mutated))
            run(executable, work, "prove", keys, statement, bad_witness, work / "bad.bin", accept=False)
            print(f"Rejected invalid {name} witness")
        bad_result = Adapter(
            Matrix((tuple(original_private["final_a"]),)),
            Matrix(tuple((value,) for value in original_private["final_b"])),
        )
        changed = list(bad_result.a.rows[0])
        changed[0] += 1
        bad_result = Adapter(Matrix((tuple(changed),)), bad_result.b)
        config, base, initial, x, g, context, salt = synthetic_inputs()
        forged_statement = work / "forged-statement.bin"
        forged_statement.write_bytes(describe_step(context, config, base, initial, x, g, salt, bad_result).to_bytes())
        original_private["final_a"][0] += 1
        bad_witness.write_text(json.dumps(original_private))
        run(executable, work, "prove", keys, forged_statement, bad_witness, work / "bad.bin", accept=False)
        print("Rejected invalid SGD result even with a matching adapter digest")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("keys", type=Path)
    arguments = parser.parse_args()
    main(arguments.executable, arguments.keys)

