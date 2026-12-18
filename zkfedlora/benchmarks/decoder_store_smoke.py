"""Audit an actual two-round decoder run through a persistent local store."""

import argparse
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from .decoder_chain_smoke import submit_clients
from .decoder_round_smoke import write_json
from .linked_smoke import flip
from .proof_smoke import run
from .resident_prover import DecoderProverRejected, ResidentDecoderProver, resident_decoder_prover


def race(executable: Path, workspace: Path, *args: Path | str) -> None:
    def operation() -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(executable), *map(str, args)], cwd=workspace,
            text=True, capture_output=True, timeout=180,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(operation) for _ in range(2)]
        results = [future.result() for future in futures]
    successful = [result for result in results if result.returncode == 0]
    failed = [result for result in results if result.returncode != 0]
    if len(successful) != 1 or len(failed) != 1 or not any(
        phrase in failed[0].stderr for phrase in
        ("active round changed", "is not active", "is already active")
    ):
        raise RuntimeError(f"expected one commit and one concurrency rejection: {results!r}")
    print(successful[0].stdout.strip().splitlines()[-1])
    print(f"Concurrent attempt rejected: {failed[0].stderr.strip()}")


def check_resident_rejection(worker: ResidentDecoderProver, client: Path, directory: Path) -> None:
    membership = json.loads((client / "membership.json").read_text(encoding="utf-8"))
    membership["siblings"][0] = flip(bytes.fromhex(membership["siblings"][0]), -1).hex()
    altered, rejected = directory / "wrong-membership.json", directory / "rejected.bin"
    write_json(altered, membership)
    try:
        worker.prove(client / "statement.bin", client / "witness.json", altered, rejected)
    except DecoderProverRejected as err:
        if "constraint" not in str(err) or rejected.exists():
            raise RuntimeError("unexpected rejection or unexpected decoder bundle") from err
    else:
        raise RuntimeError("resident prover accepted a wrong Merkle path")
    print("Resident prover rejected a wrong Merkle path and kept its worker available")


def main(executable: Path, keys: Path, *, resident: bool = False) -> None:
    executable, keys = executable.resolve(), keys.resolve()
    vk = keys / "vk.bin"
    with TemporaryDirectory(prefix="zkfed-store-") as directory, ExitStack() as requests:
        work = Path(directory)
        fixture1, fixture2 = work / "fixture-1", work / "fixture-2"
        incoming1, incoming2 = work / "incoming-1", work / "incoming-2"
        store = work / "store"
        run(executable, work, "decoder-round-fixture", fixture1, accept=True)
        genesis = fixture1 / "round.json"
        run(executable, work, "init-decoder-store", vk, genesis, store, accept=True)

        def status() -> dict:
            return json.loads(run(executable, work, "decoder-store-status", store, accept=True))

        initial = status()
        plan = json.loads(run(executable, work, "decoder-store-plan", store, accept=True))
        if initial["revision"] != 1 or initial["history"] or plan != json.loads(genesis.read_text()):
            raise RuntimeError("unexpected initial store state")

        empty = work / "empty"
        empty.mkdir()
        run(executable, work, "finalize-decoder-store-round", store, "1", empty,
            accept=False, diagnostic="needs 2 valid clients")
        if status() != initial:
            raise RuntimeError("a below-threshold finalization mutated the store")
        print("Below-threshold finalization left the prior revision intact")

        workers = None
        if resident:
            workers = {client: requests.enter_context(resident_decoder_prover(executable, keys))
                       for client in (7, 9)}
            check_resident_rejection(workers[7], fixture1 / "clients" / "client-7", work)
        incoming1.mkdir()
        submit_clients(executable, keys, fixture1, incoming1, workers=workers)
        race(executable, work, "finalize-decoder-store-round", store, "1", incoming1)
        first = status()
        if first["revision"] != 2 or first["active"] is not None or len(first["history"]) != 1:
            raise RuntimeError("first round was not published exactly once")
        first_directory = store / "snapshots" / first["history"][0]["directory"]
        snapshot_files = {"statement.bin", "decoder.bin", "adapter.json"}
        for client in ("client-7", "client-9"):
            if set(path.name for path in (first_directory / "submissions" / client).iterdir()) != snapshot_files:
                raise RuntimeError("snapshot contains something other than the public submission")
        first_result = first_directory / "result.json"
        persisted = json.loads(first_result.read_text())
        (incoming1 / "client-7" / "adapter.json").write_text("{}", encoding="utf-8")

        # A process that dies before manifest publication can leave a directory.
        orphan = store / "snapshots" / "snapshot-999999999999"
        orphan.mkdir()
        (orphan / "result.json").write_text("{}", encoding="utf-8")
        run(executable, work, "decoder-next-fixture", fixture1, first_result, fixture2, accept=True)
        race(executable, work, "open-decoder-store-round", store, fixture2 / "schedule.json")
        active = status()
        if (active["revision"] != 3 or active["active"]["round"] != 2 or
                active["active"]["parent_state"] != persisted["state_digest"] or
                active["active"]["initial_adapter"] != persisted["adapter_digest"]):
            raise RuntimeError("restarted server did not inherit the persisted head")
        run(executable, work, "finalize-decoder-store-round", store, "1", incoming1,
            accept=False, diagnostic="round 1 is not active")

        incoming2.mkdir()
        submit_clients(executable, keys, fixture2, incoming2, workers=workers)
        output = run(executable, work, "finalize-decoder-store-round", store, "2", incoming2, accept=True)
        print(output.strip().splitlines()[-1])
        final = status()
        if final["revision"] != 4 or final["active"] is not None or len(final["history"]) != 2:
            raise RuntimeError("wrong durable history after round two")

        independent = work / "auditor"
        independent.mkdir()
        shutil.copytree(store, independent / "store")
        shutil.copy2(vk, independent / "vk.bin")
        shutil.copy2(genesis, independent / "genesis.json")
        shutil.copy2(fixture2 / "chain-schedule.json", independent / "schedule.json")
        audit = ("audit-decoder-store", "vk.bin", "genesis.json", "schedule.json", "store")
        output = run(executable, independent, *audit, accept=True)
        if f"ACCEPT STORE 2 rounds, head round 2 state {final['history'][-1]['state_digest']}" not in output:
            raise RuntimeError("independent auditor did not recover the persisted head")
        print(output.strip().splitlines()[-1])

        copied = independent / "store" / "snapshots" / first["history"][0]["directory"] / "result.json"
        forged = json.loads(copied.read_text())
        forged["adapter"]["a"][0] += 1
        write_json(copied, forged)
        run(executable, independent, *audit, accept=False, diagnostic="snapshot result digest mismatch")
        print("Rejected a tampered snapshot result")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("keys", type=Path)
    parser.add_argument("--resident", action="store_true", help="keep one local prover per client across rounds")
    args = parser.parse_args()
    main(args.executable, args.keys, resident=args.resident)

