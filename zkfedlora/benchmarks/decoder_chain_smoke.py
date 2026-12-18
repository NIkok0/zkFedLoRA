"""Generate two real rounds and independently verify the inherited model state."""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from .decoder_smoke import DECODER_PREFIX, STEP_PREFIX
from .decoder_round_smoke import write_json
from .linked_smoke import flip
from .proof_smoke import run
from .resident_prover import ResidentDecoderProver


def submit_clients(executable: Path, keys: Path, fixture: Path, submissions: Path, *,
                   workers: dict[int, ResidentDecoderProver] | None = None) -> None:
    def submit(client_id: int) -> None:
        client = fixture / "clients" / f"client-{client_id}"
        public = submissions / f"client-{client_id}"
        public.mkdir(parents=True)
        for name in ("statement.bin", "adapter.json"):
            shutil.copy2(client / name, public / name)
        paths = (client / "statement.bin", client / "witness.json", client / "membership.json",
                 public / "decoder.bin")
        if workers is None:
            run(executable, client, "prove-decoder", keys, *paths, accept=True)
        else:
            workers[client_id].prove(*paths)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(submit, (7, 9)))


def main(executable: Path, keys: Path) -> None:
    executable, keys = executable.resolve(), keys.resolve()
    vk = keys / "vk.bin"
    with TemporaryDirectory(prefix="zkfed-chain-") as directory:
        work = Path(directory)
        fixtures = [work / "fixture-1", work / "fixture-2"]
        chain = work / "chain"
        r1, r2 = (chain / f"round-{number}" for number in (1, 2))
        for round_dir in (r1, r2):
            round_dir.mkdir(parents=True)

        run(executable, work, "decoder-round-fixture", fixtures[0], accept=True)
        genesis = work / "genesis.json"
        shutil.copy2(fixtures[0] / "round.json", genesis)
        shutil.copy2(genesis, r1 / "plan.json")
        submit_clients(executable, keys, fixtures[0], r1 / "submissions")
        for target in (r1, r2):
            if target == r2:
                run(executable, work, "decoder-next-fixture", fixtures[0], r1 / "result.json", fixtures[1], accept=True)
                run(executable, work, "plan-next-decoder-round", vk, r1 / "plan.json",
                    r1 / "submissions", r1 / "result.json", fixtures[1] / "schedule.json", r2 / "plan.json", accept=True)
                submit_clients(executable, keys, fixtures[1], r2 / "submissions")
            result = run(executable, work, "aggregate-decoder-round", vk, target / "plan.json",
                         target / "submissions", target / "result.json", accept=True)
            print(result.strip().splitlines()[-1])

        first = json.loads((r1 / "result.json").read_text())
        second = json.loads((r2 / "result.json").read_text())
        second_plan = json.loads((r2 / "plan.json").read_text())
        if second_plan["parent_state"] != first["state_digest"] or second_plan["initial_adapter"] != first["adapter_digest"]:
            raise RuntimeError("round two did not inherit the verified round-one state")
        for client_id in (7, 9):
            witness = json.loads((fixtures[1] / "clients" / f"client-{client_id}" / "witness.json").read_text())
            if {factor: witness[factor] for factor in ("a", "b")} != first["adapter"]:
                raise RuntimeError(f"client {client_id} did not start from the round-one adapter")
        if second["adapter"] == first["adapter"]:
            raise RuntimeError("second round made no model update")

        audit = work / "audit"
        audit.mkdir()
        shutil.copytree(chain, audit / "chain")
        shutil.copy2(vk, audit / "vk.bin")
        shutil.copy2(genesis, audit / "genesis.json")
        shutil.copy2(fixtures[1] / "chain-schedule.json", audit / "chain-schedule.json")
        verify = ("verify-decoder-chain", "vk.bin", "genesis.json", "chain-schedule.json", "chain")
        answer = run(executable, audit, *verify, accept=True)
        if f"ACCEPT CHAIN 2 rounds, head round 2 state {second['state_digest']}" not in answer:
            raise RuntimeError("independent auditor did not verify the expected chain head")
        print(answer.strip().splitlines()[-1])

        audit_plan = audit / "chain" / "round-2" / "plan.json"
        original_plan = audit_plan.read_bytes()
        for field in ("parent_state", "initial_adapter"):
            changed = json.loads(original_plan)
            changed[field] = "00" * 32
            write_json(audit_plan, changed)
            run(executable, audit, *verify, accept=False, diagnostic="plan does not match the authorized chain")
            print(f"Rejected a different round-two {field}")
        audit_plan.write_bytes(original_plan)

        result_file = audit / "chain" / "round-2" / "result.json"
        result_file.rename(result_file.with_suffix(".held"))
        run(executable, audit, *verify, accept=False, diagnostic="round 2")
        print("Rejected a chain missing its scheduled last round")

        first_result = r1 / "result.json"
        forged_receipt = work / "forged-previous.json"
        first["state_digest"] = "11" * 32
        write_json(forged_receipt, first)
        rejected_plan = work / "rejected-plan.json"
        run(executable, work, "plan-next-decoder-round", vk, r1 / "plan.json", r1 / "submissions", forged_receipt,
            fixtures[1] / "schedule.json", rejected_plan, accept=False, diagnostic="round result differs")
        if rejected_plan.exists():
            raise RuntimeError("a false prior receipt produced a next plan")
        print("Rejected a forged previous state before issuing a new round plan")

        second_client = r2 / "submissions" / "client-7"
        second_statement = second_client / "statement.bin"
        previous_snapshot = r1 / "submissions" / "client-7"
        valid = second_statement.read_bytes()
        rejected = work / "rejected-round.json"
        aggregate = ("aggregate-decoder-round", vk, r2 / "plan.json", r2 / "submissions", rejected)
        initial_offset = len(DECODER_PREFIX) + len(STEP_PREFIX) + 88 + 64
        second_statement.write_bytes(flip(valid, initial_offset))
        run(executable, work, *aggregate, accept=False, diagnostic="unauthorized_statement")
        print("Rejected a round-two submission bound to a different initial adapter")

        for name in ("statement.bin", "adapter.json", "decoder.bin"):
            shutil.copy2(previous_snapshot / name, second_client / name)
        run(executable, work, *aggregate, accept=False, diagnostic="unauthorized_statement")
        if rejected.exists():
            raise RuntimeError("replayed submissions produced a round result")
        print("Rejected a previously valid proof replayed by the same client in round two")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("keys", type=Path)
    args = parser.parse_args()
    main(args.executable, args.keys)

