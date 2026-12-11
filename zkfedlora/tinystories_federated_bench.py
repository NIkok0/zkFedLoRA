"""Audit two real TinyStories LoRA rounds against an independent dense Q16 reference."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from time import perf_counter

from .arithmetic import StepConfig
from .decoder_rank_bench import verify_failure
from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .decoder_smoke import flatten, matrix
from .layer import Adapter, dense_step, low_rank_step
from .phase5_bench import append_csv, profiled_child
from .statement import StepContext
from .tinystories_projection_bench import (
    DATA_REVISION, LAYER, MODEL_REVISION, POSITIONS, RANK, WIDTH,
    load_training_projection, projection_witness, quantize, training_trace,
)


CLIENTS = (7, 9)
STEPS, ROUNDS = 2, 2
CONFIG = StepConfig()


def encoded(adapter: Adapter) -> dict[str, list[int]]:
    return {"a": flatten(adapter.a), "b": flatten(adapter.b)}


def adapter_from_json(data: dict, *, rank=RANK) -> Adapter:
    return Adapter(matrix(data["a"], WIDTH), matrix(data["b"], rank))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def data_windows(dataset: Path, tokenizer, output: Path):
    stories = dataset.read_text(encoding="utf-8").split("<|endoftext|>")
    shards, seen = {}, set()
    for client, offset in zip(CLIENTS, (0, 100), strict=True):
        shard = shards[client] = []
        for row in range(offset, min(offset + 100, len(stories))):
            ids = tokenizer.encode(stories[row].strip(), add_special_tokens=False)[:POSITIONS + 1]
            if len(ids) != POSITIONS + 1 or tuple(ids) in seen:
                continue
            seen.add(tuple(ids))
            shard.append(ids)
            append_csv(output / "data_shards.csv", [
                dict(client=client, window=len(shard)-1, dataset_row=row,
                     token_window_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest()),
            ])
            if len(shard) == STEPS * ROUNDS:
                break
        if len(shard) != STEPS * ROUNDS:
            raise RuntimeError(f"not enough distinct windows in client {client}'s shard")
    return shards


def average_reference(adapters: list[Adapter]) -> dict:
    left, right = map(encoded, adapters)
    return {name: [(a + b + 1) // 2 for a, b in zip(left[name], right[name], strict=True)]
            for name in ("a", "b")}


def main(args: argparse.Namespace) -> None:
    tool, keys, model_path, dataset, work, output = (
        getattr(args, key).resolve() for key in ("tool", "keys", "model", "dataset", "work", "output")
    )
    if args.threads < 1:
        raise ValueError("thread count must be positive")
    work.mkdir()
    output.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads), "ZKFED_ROUND_VERIFY_WORKERS": "2",
           "ZKFED_ROUND_REUSE_PARAMETERS": "1"}
    vk = keys / "vk.bin"

    def command(name, *values):
        return profiled_child([str(tool), name, *map(str, values)], env)

    model, tokenizer, projection, versions = load_training_projection(model_path, args.threads)
    ref_model, _, ref_projection, _ = load_training_projection(model_path, args.threads)
    base = matrix(quantize(projection.layer.weight.T, CONFIG.scale), WIDTH)
    initial = Adapter(matrix(quantize(projection.a, CONFIG.scale), WIDTH),
                      matrix(quantize(projection.b, CONFIG.scale), RANK))
    shards = data_windows(dataset, tokenizer, output)
    base_path, adapter_path = work / "base.json", work / "initial.json"
    write_json(base_path, flatten(base))
    write_json(adapter_path, encoded(initial))
    bindings = json.loads(command("projection-round-bindings", base_path, adapter_path)[0])
    checkpoint = sha256(model_path / "pytorch_model.bin")
    dataset_hash = sha256(dataset)
    run_id = hashlib.sha256(f"tinystories-verified-fl:{checkpoint}:{dataset_hash}".encode()).hexdigest()
    parent = hashlib.sha256(b"tinystories-federated-genesis").hexdigest()
    clients = [dict(client_id=client, dataset_root="", slot=0) for client in CLIENTS]
    genesis = work / "genesis.json"
    write_json(genesis, dict(version="zkfedlora/decoder-round/v3", run_id=run_id, round=1,
                            parent_state=parent, **bindings, min_accepted=2, local_steps=STEPS,
                            proof_scope="projection", clients=clients))
    next_round = dict(version="zkfedlora/decoder-schedule/v3", round=2, min_accepted=2, local_steps=STEPS, clients=clients)
    schedule = work / "next.json"
    write_json(schedule, next_round)
    chain_schedule = work / "chain-schedule.json"
    write_json(chain_schedule, dict(version="zkfedlora/decoder-chain/v3", rounds=[next_round]))
    store = work / "store"
    command("init-decoder-store", vk, genesis, store)

    def prove_step(number, client, step, plan, start, private, public):
        started = perf_counter()
        ids = shards[client][(number - 1) * STEPS + step]
        loss, x, g = training_trace(model, projection, ids, start)
        result = low_rank_step(CONFIG, base, start, x, g).result
        train_ms = (perf_counter() - started) * 1000
        private.mkdir(parents=True)
        public.mkdir(parents=True)
        witness, context = private / "witness.json", private / "context.bin"
        write_json(witness, projection_witness(base, start, x, g, result))
        context.write_bytes(StepContext(bytes.fromhex(plan["run_id"]), number, client, step,
                                        bytes.fromhex(plan["parent_state"])).encode())
        statement, bundle = public / "statement.bin", public / "decoder.bin"
        command("projection-statement", context, witness, statement)
        _, prove_ms, _ = command("prove-linked", keys, statement, witness, bundle)
        write_json(public / "adapter.json", encoded(result.updated))
        upload = sum(p.stat().st_size for p in public.iterdir())
        return result.updated, dict(round=number, client=client, step=step, next_token_loss=loss,
                                    train_q16_ms=train_ms, prove_cold_ms=prove_ms,
                                    proof_bytes=bundle.stat().st_size, upload_bytes=upload)

    def verify_round_independently(plan_path, snapshot, number):
        audit = work / f"auditor-{number}"
        shutil.copytree(snapshot, audit)
        receipt = read_json(audit / "result.json")
        message, elapsed, _ = command("verify-decoder-round", vk, plan_path, audit / "submissions", audit / "result.json")
        if f"ACCEPT ROUND {number} {receipt['state_digest']}" not in message:
            raise RuntimeError("round receipt was not independently verified")
        return receipt, elapsed

    proof_initial, ref_initial = initial, initial
    first_plan = first_incoming = first_terminal = None
    prior_receipt = None
    for number in range(1, ROUNDS + 1):
        actual_plan = json.loads(command("decoder-store-plan", store)[0])
        plan_path = work / f"authorized-{number}.json"
        write_json(plan_path, actual_plan)
        if number == 1 and actual_plan != read_json(genesis):
            raise RuntimeError("store genesis differs from the authorized plan")
        if prior_receipt and (actual_plan["parent_state"] != prior_receipt["state_digest"] or
                              actual_plan["initial_adapter"] != prior_receipt["adapter_digest"]):
            raise RuntimeError("round did not start from the audited global checkpoint")
        incoming = work / f"submissions-{number}"
        ref_terminals = []
        round_upload, proof_times, training_times = 0, [], []
        for client in CLIENTS:
            proof_adapter, ref_adapter = proof_initial, ref_initial
            for step in range(STEPS):
                path = f"client-{client}/step-{step}"
                proof_adapter, row = prove_step(number, client, step, actual_plan, proof_adapter,
                                                work / f"private-{number}" / path, incoming / path)
                ids = shards[client][(number - 1) * STEPS + step]
                _, ref_x, ref_g = training_trace(ref_model, ref_projection, ids, ref_adapter)
                ref_adapter = dense_step(CONFIG, base, ref_adapter, ref_x, ref_g).updated
                if proof_adapter != ref_adapter:
                    raise RuntimeError(f"dense Q16 reference differs at round {number}, client {client}, step {step}")
                append_csv(output / "client_steps.csv", [{**row, "dense_reference_equal": 1}])
                proof_times.append(row["prove_cold_ms"])
                training_times.append(row["train_q16_ms"])
                round_upload += row["upload_bytes"]
                if number == 1 and client == CLIENTS[0] and step == 0:
                    first_terminal = proof_adapter
                print(f"Round {number}, client {client}, step {step}: proved and matched dense Q16 reference", flush=True)
            ref_terminals.append(ref_adapter)
        reference = average_reference(ref_terminals)
        _, aggregation_ms, _ = command("finalize-decoder-store-round", store, number, incoming)
        status = json.loads(command("decoder-store-status", store)[0])
        snapshot = store / "snapshots" / status["history"][-1]["directory"]
        receipt, audit_ms = verify_round_independently(plan_path, snapshot, number)
        if receipt["rejected"] or [r["client_id"] for r in receipt["accepted"]] != list(CLIENTS):
            raise RuntimeError("unexpected admission outcome")
        if any(not row.get("local_chain_digest") for row in receipt["accepted"]):
            raise RuntimeError("multi-step receipt did not bind each client chain")
        if receipt["adapter"] != reference:
            raise RuntimeError("verified FedAvg differs from the independent Q16 reference")
        elements = sum(map(len, reference.values()))
        append_csv(output / "rounds.csv", [
            dict(round=number, clients=2, verified_steps=4, reference_elements=elements, mismatches=0,
                 training_ms=sum(training_times), prove_cold_ms=sum(proof_times), upload_bytes=round_upload,
                 verify_aggregate_store_ms=aggregation_ms, independent_audit_ms=audit_ms,
                 initial_adapter=actual_plan["initial_adapter"], final_adapter=receipt["adapter_digest"],
                 parent_state=receipt["parent_state"], state=receipt["state_digest"]),
        ])
        if number == 1:
            first_plan, first_incoming = actual_plan, incoming
            command("open-decoder-store-round", store, schedule)
        prior_receipt = receipt
        proof_initial, ref_initial = adapter_from_json(receipt["adapter"]), adapter_from_json(reference)
        print(f"Round {number}: independent audit accepted and all {elements} adapter entries match FedAvg", flush=True)

    audit_store = work / "chain-auditor"
    shutil.copytree(store, audit_store)
    audit, chain_audit_ms, _ = command("audit-decoder-store", vk, genesis, chain_schedule, audit_store)
    if f"ACCEPT STORE 2 rounds, head round 2 state {prior_receipt['state_digest']}" not in audit:
        raise RuntimeError("fresh full-chain audit rejected")

    # Negative cases use the exact round-1 authorization and at least one genuine proof.
    neg = work / "negative-submissions"
    shutil.copytree(first_incoming, neg)
    target = neg / f"client-{CLIENTS[0]}"
    result_path = work / "unexpected-result.json"
    aggregate = [str(tool), "aggregate-decoder-round", str(vk), str(genesis), str(neg), str(result_path)]

    def reject(name, reason):
        verify_failure(aggregate, env, reason)
        if result_path.exists():
            raise RuntimeError("rejected submission published a round")
        append_csv(output / "negative_checks.csv", [dict(case=name, reason=reason, published=0)])

    (target / "step-1").rename(target / "original")
    reject("missing_step", "local_step_1_invalid_statement")
    shutil.copytree(target / "step-0", target / "step-1")
    reject("reordered_step", "local_step_1_unauthorized_statement")
    (target / "step-1").rename(target / "reordered")
    wrong = encoded(first_terminal)
    wrong["a"][0] += 1
    prove_step(1, CLIENTS[0], 1, first_plan, adapter_from_json(wrong), work / "private-negative", target / "step-1")
    command("verify-linked", vk, target / "step-1" / "statement.bin", target / "step-1" / "decoder.bin")
    reject("valid_proof_wrong_predecessor", "local_step_1_unauthorized_statement")
    print("Rejected all three invalid chains. The wrong-predecessor proof verified individually.", flush=True)

    metadata = dict(model="roneneldan/TinyStories-1M", model_revision=MODEL_REVISION, checkpoint_sha256=checkpoint,
                    dataset="roneneldan/TinyStories", data_revision=DATA_REVISION, dataset_sha256=dataset_hash,
                    dataset_file=dataset.name, layer=LAYER, width=WIDTH, rank=RANK, positions=POSITIONS,
                    clients=CLIENTS, local_steps=STEPS, rounds=ROUNDS, learning_rate_q=CONFIG.learning_rate_q,
                    gomaxprocs=args.threads, verify_workers=2, vk_sha256=sha256(vk), chain_audit_ms=chain_audit_ms,
                    executable_sha256=sha256(tool), **versions)
    (output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tool", "keys", "model", "dataset", "work", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
