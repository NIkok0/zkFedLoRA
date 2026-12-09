"""Exercise a public round, its independent auditor, and admission failures."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .decoder_smoke import DECODER_PREFIX
from .linked_smoke import flip
from .proof_smoke import run


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def main(executable: Path, keys: Path) -> None:
    executable, keys = executable.resolve(), keys.resolve()
    with TemporaryDirectory(prefix="zkfed-round-") as directory:
        work = Path(directory)
        fixture = work / "fixture"
        run(executable, work, "decoder-round-fixture", fixture, accept=True)
        server = work / "server"
        submissions = server / "submissions"
        submissions.mkdir(parents=True)
        plan = server / "round.json"
        shutil.copy2(fixture / "round.json", plan)
        public_files = ("statement.bin", "adapter.json", "decoder.bin")
        for client_id in (7, 9):
            client = fixture / "clients" / f"client-{client_id}"
            run(executable, work, "prove-decoder", keys, client / "statement.bin", client / "witness.json",
                client / "membership.json", client / "decoder.bin", accept=True)
            submission = submissions / f"client-{client_id}"
            submission.mkdir()
            for name in public_files:
                shutil.copy2(client / name, submission / name)
            print(f"Client {client_id} produced a decoder proof")

        # An authorized client tries to reuse a different client's valid submission.
        shutil.copytree(submissions / "client-7", submissions / "client-11")
        result = server / "result.json"
        args = ("aggregate-decoder-round", keys / "vk.bin", plan, submissions)
        print(run(executable, server, *args, result, accept=True).strip())
        receipt = json.loads(result.read_text())
        if [entry["client_id"] for entry in receipt["accepted"]] != [7, 9]:
            raise RuntimeError("unexpected accepted clients")
        if receipt["rejected"] != [{"client_id": 11, "reason": "unauthorized_statement"}]:
            raise RuntimeError("replayed client was not rejected")

        updates = [json.loads((submissions / f"client-{client_id}" / "adapter.json").read_text())
                   for client_id in (7, 9)]
        expected = {factor: [(left + right + 1) // 2 for left, right in
                             zip(updates[0][factor], updates[1][factor], strict=True)]
                    for factor in ("a", "b")}
        if receipt["adapter"] != expected or updates[0] == updates[1]:
            raise RuntimeError("unexpected FedAvg result")

        auditor = work / "auditor"
        shutil.copytree(server, auditor)
        shutil.copy2(keys / "vk.bin", auditor / "vk.bin")
        audit_args = ("verify-decoder-round", "vk.bin", "round.json", "submissions", "result.json")
        answer = run(executable, auditor, *audit_args, accept=True)
        if f"ACCEPT ROUND 1 {receipt['state_digest']}" not in answer:
            raise RuntimeError("auditor got a different state commitment")
        print("Independent verifier recomputed the proof set, aggregate, and state digest")

        # Reordering the public authorization list has a canonical interpretation.
        authorized = json.loads((auditor / "round.json").read_text())
        authorized["clients"].reverse()
        write_json(auditor / "round.json", authorized)
        run(executable, auditor, *audit_args, accept=True)

        receipt["adapter"]["a"][0] += 1
        write_json(auditor / "result.json", receipt)
        run(executable, auditor, *audit_args, accept=False, diagnostic="round result differs")
        print("Rejected an altered aggregate")

        second = submissions / "client-9"
        artifact = second / "adapter.json"
        original_artifact = artifact.read_bytes()
        substituted = json.loads(original_artifact)
        substituted["a"][0] += 1
        write_json(artifact, substituted)
        rejected = server / "rejected.json"
        run(executable, server, *args, rejected, accept=False, diagnostic="adapter_mismatch")
        artifact.write_bytes(original_artifact)
        print("Rejected adapter substitution and withheld finalization below threshold")

        proof = second / "decoder.bin"
        original_proof = proof.read_bytes()
        proof.write_bytes(flip(original_proof, -1))
        run(executable, server, *args, rejected, accept=False, diagnostic="invalid_proof")
        proof.write_bytes(original_proof)
        print("Rejected a bound adapter with an invalid proof")

        statement = second / "statement.bin"
        round_offset = len(DECODER_PREFIX) + len(b"zkfedlora/projection-sgd/v1\x00") + 32
        statement.write_bytes(flip(statement.read_bytes(), round_offset))
        run(executable, server, *args, rejected, accept=False, diagnostic="unauthorized_statement")
        print("Rejected a statement from a different round")

        duplicate = json.loads(plan.read_text())
        duplicate["clients"].append(duplicate["clients"][0])
        write_json(plan, duplicate)
        run(executable, server, *args, rejected, accept=False, diagnostic="duplicate round client")
        if rejected.exists():
            raise RuntimeError("a failed round produced a result file")
        print("Rejected duplicate authorization without publishing a state")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("keys", type=Path)
    args = parser.parse_args()
    main(args.executable, args.keys)

