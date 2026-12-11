"""Prove 1, 2, and 4 local steps and audit two persistent federated rounds."""

import argparse
import hashlib
import json
import os
import shutil
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .decoder_rank_bench import verify_failure
from .decoder_round_parallel_bench import check_fedavg, sha256
from .decoder_round_smoke import write_json
from .phase5_bench import append_csv, profiled_child
from .resident_prover import resident_decoder_prover


STEP_COUNTS = (1, 2, 4)
CLIENTS = 2
MAX_STEPS = max(STEP_COUNTS)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main(args: argparse.Namespace) -> None:
    tool, keys = args.tool.resolve(), args.keys.resolve()
    args.output.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads), "ZKFED_DECODER_MATRIX": "low-rank-batched",
           "ZKFED_ROUND_VERIFY_WORKERS": "2", "ZKFED_ROUND_REUSE_PARAMETERS": "1"}

    def command(name, *values):
        return profiled_child([str(tool), name, *map(str, values)], env)

    def prove_round(prover, fixture, incoming, number, clients):
        incoming.mkdir()
        for client in clients:
            client_name = f"client-{client['client_id']}"
            for step in range(MAX_STEPS):
                source = fixture / "clients" / client_name / f"step-{step}"
                dest = incoming / client_name / f"step-{step}"
                dest.mkdir(parents=True)
                for filename in ("statement.bin", "adapter.json"):
                    shutil.copy2(source / filename, dest / filename)
                start = perf_counter()
                prover.prove(source / "statement.bin", source / "witness.json", source / "membership.json",
                             dest / "decoder.bin")
                elapsed = (perf_counter() - start) * 1000
                append_csv(args.output / "step_proofs.csv", [
                    dict(round=number, client=client["client_id"], step=step, prove_ms=elapsed,
                         proof_bytes=(dest / "decoder.bin").stat().st_size),
                ])
            print(f"Proved all {MAX_STEPS} local steps for round {number}, {client_name}", flush=True)

    with TemporaryDirectory(prefix="zkfed-local-steps-") as directory:
        work = Path(directory)
        first, second = work / "first", work / "second"
        incoming, next_incoming = work / "incoming", work / "next-incoming"
        store = work / "store"
        vk = keys / "vk.bin"
        command("decoder-round-fixture", first, CLIENTS, MAX_STEPS)
        genesis = first / "round.json"
        plan = load(genesis)
        clients = plan["clients"]
        with resident_decoder_prover(tool, keys, env=env) as prover:
            prove_round(prover, first, incoming, 1, clients)
            for steps in STEP_COUNTS:
                submitted, terminals = work / f"steps-{steps}", work / f"terminal-{steps}"
                for client in clients:
                    name = f"client-{client['client_id']}"
                    if steps == 1:
                        shutil.copytree(incoming / name / "step-0", submitted / name)
                    else:
                        for step in range(steps):
                            shutil.copytree(incoming / name / f"step-{step}", submitted / name / f"step-{step}")
                    shutil.copytree(incoming / name / f"step-{steps-1}", terminals / name)
                plan_path = work / f"plan-{steps}.json"
                write_json(plan_path, {**plan, "local_steps": steps})
                times = []
                canonical = None
                for trial in range(7):
                    result_path = work / f"result-{steps}-{trial}.json"
                    _, elapsed, _ = command("aggregate-decoder-round", vk, plan_path, submitted, result_path)
                    receipt = result_path.read_bytes()
                    if trial == 0:
                        canonical = receipt
                        parsed = json.loads(receipt)
                        check_fedavg(parsed, clients, terminals)
                        if any(("local_chain_digest" in item) != (steps > 1) for item in parsed["accepted"]):
                            raise RuntimeError("receipt omitted the local chain commitment")
                        command("verify-decoder-round", vk, plan_path, submitted, result_path)
                    elif receipt != canonical:
                        raise RuntimeError("same local chains produced different receipts")
                    if trial:
                        times.append(elapsed)
                        append_csv(args.output / "round_trials.csv", [
                            dict(local_steps=steps, clients=CLIENTS, trial=trial, aggregation_ms=elapsed,
                                 receipt_sha256=hashlib.sha256(receipt).hexdigest()),
                        ])
                per_client = sum((incoming / f"client-{clients[0]['client_id']}" / f"step-{step}" / "decoder.bin").stat().st_size
                                 for step in range(steps))
                append_csv(args.output / "round_medians.csv", [
                    dict(local_steps=steps, clients=CLIENTS, verified_proofs=steps*CLIENTS,
                         proof_bytes_per_client=per_client, aggregation_ms=statistics.median(times)),
                ])
                print(f"Audited {steps} local steps for both clients", flush=True)

            wrong = work / "wrong"
            shutil.copytree(incoming, wrong)
            affected = wrong / f"client-{clients[0]['client_id']}"
            blocked = work / "blocked.json"
            aggregate = [str(tool), "aggregate-decoder-round", str(vk), str(genesis), str(wrong), str(blocked)]
            (affected / "step-1").rename(affected / "detached")
            verify_failure(aggregate, env, "local_step_1_invalid_statement")
            (affected / "step-2").rename(affected / "step-1")
            verify_failure(aggregate, env, "local_step_1_unauthorized_statement")
            if blocked.exists():
                raise RuntimeError("published an incomplete or reordered chain")

            command("init-decoder-store", vk, genesis, store)
            command("finalize-decoder-store-round", store, 1, incoming)
            status, _, _ = command("decoder-store-status", store)
            frozen = store / "snapshots" / json.loads(status)["history"][0]["directory"]
            first_result = frozen / "result.json"
            snapshots = list((frozen / "submissions").glob("client-*/step-*/*"))
            if len(snapshots) != CLIENTS * MAX_STEPS * 3 or any(
                path.name not in {"statement.bin", "adapter.json", "decoder.bin"} for path in snapshots
            ):
                raise RuntimeError("snapshot omitted public steps or stored private inputs")
            command("decoder-next-fixture", first, first_result, second)
            command("open-decoder-store-round", store, second / "schedule.json")
            prove_round(prover, second, next_incoming, 2, clients)
            command("finalize-decoder-store-round", store, 2, next_incoming)
            audit, _, _ = command("audit-decoder-store", vk, genesis, second / "chain-schedule.json", store)
            if "ACCEPT STORE 2 rounds" not in audit:
                raise RuntimeError("independent multi-step store audit failed")
            print(audit.strip().splitlines()[-1], flush=True)
    metadata = dict(gomaxprocs=args.threads, workers=2, local_steps=STEP_COUNTS, clients=CLIENTS,
                    stateful_rounds=2, executable_sha256=sha256(tool), vk_sha256=sha256(keys / "vk.bin"))
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tool", "keys", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
