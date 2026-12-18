"""Run paired four-client TinyStories-1M LoRA chains with verified aggregation."""

import argparse
import hashlib
import json
import math
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from .aggregation_error_bench import CONFIG, TOLERANCE_DENOMINATOR, candidate_for, gram_squared
from .decoder_rank_bench import verify_failure
from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .decoder_smoke import flatten
from .layer import dense_step, low_rank_step
from .phase5_bench import append_csv, profiled_child
from .statement import StepContext
from .tinystories_federated_bench import adapter_from_json, encoded, read_json
from .tinystories_projection_bench import (
    DATA_REVISION, LAYER, MODEL_REVISION, POSITIONS, RANK, WIDTH,
    load_training_projection, projection_witness, initial_adapter, projection_base, set_projection_adapter, training_trace,
)


CLIENTS = (7, 9, 11, 13)
STEPS, ROUNDS, HELDOUT = 2, 2, 128
MODES = ("factor", "gram")
WEIGHTS = (1,) * len(CLIENTS)
DENOMINATOR = sum(WEIGHTS) * CONFIG.scale**2
THRESHOLD = DENOMINATOR**2 // TOLERANCE_DENOMINATOR**2


def token_windows(dataset, tokenizer, output):
    stories = dataset.read_text(encoding="utf-8").split("<|endoftext|>")
    seen = set()

    def select(start, stop, count, split, client=""):
        windows = []
        for row in range(start, min(stop, len(stories))):
            ids = tuple(tokenizer.encode(stories[row].strip(), add_special_tokens=False)[:POSITIONS + 1])
            if len(ids) != POSITIONS + 1 or ids in seen:
                continue
            seen.add(ids)
            append_csv(output / "data_windows.csv", [dict(
                split=split, client=client, index=len(windows), dataset_row=row,
                window_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            )])
            windows.append(ids)
            if len(windows) == count:
                return windows
        raise RuntimeError(f"insufficient distinct windows for {split} {client}")

    train = {client: select(100*i, 100*(i+1), STEPS*ROUNDS, "train", client)
             for i, client in enumerate(CLIENTS)}
    heldout = select(1000, len(stories), HELDOUT, "heldout")
    return train, heldout


def evaluate(model, projection, adapter, windows):
    set_projection_adapter(projection, adapter)
    return evaluate_windows(model, windows)


def evaluate_windows(model, windows):
    import torch
    from torch.nn import functional as fs

    ids = torch.tensor(windows, dtype=torch.long)
    with torch.inference_mode():
        logits = torch.cat([model(batch[:, :-1], use_cache=False).logits for batch in ids.split(16)])
        return fs.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none").mean(dim=1).numpy()


def factor_average(adapters):
    columns = list(map(encoded, adapters))
    n = len(adapters)
    return {name: [(2*sum(values)+n)//(2*n)
                   for values in zip(*(adapter[name] for adapter in columns), strict=True)]
            for name in ("a", "b")}


def weight_sum(adapters):
    target = adapters[0].b.matmul(adapters[0].a)
    for adapter in adapters[1:]:
        target = target.add(adapter.b.matmul(adapter.a))
    return target


def error_squared(target, candidate):
    residual = target.add(candidate.b.matmul(candidate.a).map(lambda value: -sum(WEIGHTS)*value))
    return sum(value**2 for value in flatten(residual))


def stage_projection(command, private, submissions, context, base, start, x, g, update):
    """Keep the opening private and bind the public statement to this exact step."""
    path = Path(f"client-{context.client_id}") / f"step-{context.step_index}"
    local, public = private / path, submissions / path
    local.mkdir(parents=True)
    public.mkdir(parents=True)
    ctx, witness = local / "context.bin", local / "witness.json"
    statement, bundle = public / "statement.bin", public / "decoder.bin"
    ctx.write_bytes(context.encode())
    write_json(witness, projection_witness(base, start, x, g, update))
    write_json(public / "adapter.json", encoded(update.updated))
    command("projection-statement", ctx, witness, statement)
    return statement, witness, bundle


def train_round(command, prove, workers, model, projection, base, adapter, train, plan, directory, private, output, mode):
    run = bytes.fromhex(plan["run_id"])
    parent = bytes.fromhex(plan["parent_state"])
    round_number = plan["round"]
    tasks, terminals = [], []
    submissions = directory / "submissions"
    for client in CLIENTS:
        start = adapter
        for step in range(STEPS):
            ids = train[client][(round_number - 1)*STEPS + step]
            started = perf_counter()
            loss, x, g = training_trace(model, projection, ids, start)
            update = low_rank_step(CONFIG, base, start, x, g).result
            training_ms = (perf_counter() - started)*1000
            if update != dense_step(CONFIG, base, start, x, g):
                raise RuntimeError("Dense and low-rank client arithmetic disagree")
            context = StepContext(run, round_number, client, step, parent)
            files = stage_projection(command, private, submissions, context, base, start, x, g, update)
            row = dict(branch=mode, round=round_number, client=client, step=step, next_token_loss=loss,
                       train_q16_ms=training_ms, dense_reference_equal=1)
            tasks.append((*files, row))
            start = update.updated
        terminals.append(start)

    def prove_one(task):
        statement, witness, bundle, row = task
        _, elapsed, _ = prove(statement, witness, bundle)
        return {**row, "prove_ms_with_parallel_workers": elapsed, "bundle_bytes": bundle.stat().st_size}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(prove_one, tasks):
            append_csv(output / "client_steps.csv", [row])
            print(f"{mode} round {round_number}, client {row['client']}, step {row['step']}: proved", flush=True)
    return terminals


def finalize_round(command, local_keys, agg_keys, base, directory, private, schedule, next_plan, terminals, mode,
                   *, candidate_builder=candidate_for, rank=RANK, lifted_command=None, minimum=False):
    if minimum and (lifted_command is None or rank != 4):
        raise ValueError("minimum proof requires a 4->5 transition")
    if lifted_command is not None and mode != "gram":
        raise ValueError("rank lift requires a Gram certificate")
    vk, agg_vk = local_keys / "vk.bin", agg_keys / "vk.bin"
    plan, submissions, receipt_path = (directory / name for name in ("plan.json", "submissions", "result.json"))
    if not receipt_path.exists():
        command("aggregate-decoder-round", vk, plan, submissions, receipt_path)
    receipt = read_json(receipt_path)
    if ([r["client_id"] for r in receipt["accepted"]] != list(CLIENTS) or receipt["rejected"] or
            not all(r.get("local_chain_digest") for r in receipt["accepted"]) or
            receipt["adapter"] != factor_average(terminals)):
        raise RuntimeError("round receipt differs from independently computed client results")
    target = weight_sum(terminals)
    prove_ms, proof_bytes = 0.0, 0
    if mode == "gram":
        candidate_path = directory / "candidate.json"
        output_rank = rank + int(lifted_command is not None)
        candidate_raw = candidate_builder(target, WEIGHTS, output_rank)
        candidate = adapter_from_json(candidate_raw, rank=output_rank)
        squared = error_squared(target, candidate)
        if squared != gram_squared(terminals, candidate, WEIGHTS) or squared > THRESHOLD:
            raise RuntimeError(f"rank-{output_rank} candidate failed the preauthorized residual bound: {squared} > {THRESHOLD}")
        write_json(candidate_path, candidate_raw)
        agg_plan, proof = directory / "aggregation-plan.json", directory / "aggregation-proof.bin"
        private.mkdir(parents=True, exist_ok=True)
        agg_witness = private / "aggregation-witness.json"
        write_json(agg_witness, dict(clients=list(map(encoded, terminals)), candidate=candidate_raw))
        command("plan-aggregation-error", receipt_path, candidate_path, *WEIGHTS, THRESHOLD, agg_plan)
        if minimum:
            from .rank_lower_bound import propose_dominance
            lower, _ = propose_dominance(target.rows, [(v.b.rows, v.a.rows) for v in terminals], rank, THRESHOLD)
            lower_path = private / "lower.json"
            write_json(lower_path, lower)
            _, prove_ms, _ = command("prove-minimum-rank", agg_keys, agg_plan, agg_witness, lower_path, proof)
        else:
            _, prove_ms, _ = command("prove-aggregation-error", agg_keys, agg_plan, agg_witness, proof)
        proof_bytes = proof.stat().st_size
        advance = "plan-next-lifted-round" if lifted_command is not None else "plan-next-aggregation-round"
        _, verify_advance_ms, _ = command(advance, vk, agg_vk, plan, directory, schedule, THRESHOLD, next_plan)
    else:
        candidate_path = directory / "candidate.json"
        write_json(candidate_path, receipt["adapter"])
        candidate = adapter_from_json(receipt["adapter"], rank=rank)
        squared = error_squared(target, candidate)
        _, verify_advance_ms, _ = command("plan-next-decoder-round", vk, plan, submissions, receipt_path, schedule, next_plan)
    selected = read_json(next_plan)
    bindings = json.loads((lifted_command or command)("projection-round-bindings", base, candidate_path)[0])
    if selected["initial_adapter"] != bindings["initial_adapter"]:
        raise RuntimeError("published adapter does not match the authorized next-round checkpoint")
    return candidate, dict(
        branch=mode, round=receipt["round"], accepted_clients=len(receipt["accepted"]), verified_steps=len(CLIENTS)*STEPS,
        raw_squared_residual=squared, frobenius_error=math.sqrt(squared)/DENOMINATOR,
        aggregation_proof_ms=prove_ms, aggregation_proof_bytes=proof_bytes, verify_and_advance_ms=verify_advance_ms,
        initial_adapter=read_json(plan)["initial_adapter"], selected_adapter=selected["initial_adapter"],
        admission_state=receipt["state_digest"], selected_state=selected["parent_state"],
    )


def negative_checks(args, env, vk, agg_vk, schedule, factor_root, gram_root):
    current = gram_root / "round-1"
    output = args.work / "unexpected-plan.json"

    def reject(name, command, reason):
        verify_failure([str(args.tool), *map(str, command)], env, reason)
        if output.exists():
            raise RuntimeError("rejected transition published a plan")
        append_csv(args.output / "negative_checks.csv", [dict(case=name, rejected=1)])

    def advance(directory, threshold):
        return ("plan-next-aggregation-round", vk, agg_vk, current / "plan.json", directory, schedule, threshold, output)

    reject("verifier_threshold_mismatch", advance(current, THRESHOLD + 1), "threshold differs from the authorized policy")
    tampered = args.work / "tampered-round"
    shutil.copytree(current, tampered, copy_function=os.link)
    candidate_path = tampered / "candidate.json"
    candidate = read_json(candidate_path)
    candidate["a"][0] += 1
    candidate_path.unlink()
    write_json(candidate_path, candidate)
    reject("modified_candidate", advance(tampered, THRESHOLD), "differs from the authorized candidate")
    candidate_path.unlink()
    os.link(current / "candidate.json", candidate_path)
    proof = tampered / "aggregation-proof.bin"
    proof.unlink()
    os.link(gram_root / "round-2" / proof.name, proof)
    reject("proof_replay_from_next_round", advance(tampered, THRESHOLD), "invalid aggregation error proof")
    wrong_start = read_json(gram_root / "round-2" / "plan.json")
    wrong_start["initial_adapter"] = read_json(factor_root / "round-2" / "plan.json")["initial_adapter"]
    wrong_plan = args.work / "wrong-initial-adapter.json"
    write_json(wrong_plan, wrong_start)
    round_two = gram_root / "round-2"
    reject("round_two_from_factor_adapter", ("verify-decoder-round", vk, wrong_plan, round_two / "submissions",
                                           round_two / "result.json"), "local_step_0_unauthorized_statement")


def prepare_run(args):
    if not 1 <= args.proof_workers <= args.threads:
        raise ValueError("expected at least one thread per proof worker")
    args.work.mkdir()
    args.output.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads), "ZKFED_ROUND_VERIFY_WORKERS": "2",
           "ZKFED_ROUND_REUSE_PARAMETERS": "1"}
    return env


def prover_commands(args, env):
    proof_env = {**env, "GOMAXPROCS": str(args.threads // args.proof_workers)}
    vk, agg_vk = args.local_keys / "vk.bin", args.agg_keys / "vk.bin"

    def command(name, *values):
        return profiled_child([str(args.tool), name, *map(str, values)], env)

    def prove(statement, witness, bundle):
        return profiled_child([str(args.tool), "prove-linked", str(args.local_keys),
                               str(statement), str(witness), str(bundle)], proof_env)

    return command, prove, env, vk, agg_vk


def main(args):
    command, prove, env, vk, agg_vk = prover_commands(args, prepare_run(args))
    model, tokenizer, projection, versions = load_training_projection(args.model, args.threads)
    base = projection_base(projection, CONFIG.scale)
    initial = initial_adapter(projection, CONFIG.scale)
    train, heldout = token_windows(args.dataset, tokenizer, args.output)
    losses = {"initial_nll": evaluate(model, projection, initial, heldout)}
    base_path, initial_path = args.work / "base.json", args.work / "initial.json"
    write_json(base_path, flatten(base))
    write_json(initial_path, encoded(initial))
    bindings = json.loads(command("projection-round-bindings", base_path, initial_path)[0])
    checkpoint, dataset = sha256(args.model / "pytorch_model.bin"), sha256(args.dataset)
    run_id = hashlib.sha256(f"tinystories-paired-aggregation-v1:{checkpoint}:{dataset}".encode()).hexdigest()
    parent = hashlib.sha256(b"tinystories-paired-aggregation-genesis").hexdigest()
    clients = [dict(client_id=client, dataset_root="", slot=0) for client in CLIENTS]
    genesis = args.work / "genesis.json"
    write_json(genesis, dict(version="zkfedlora/decoder-round/v3", run_id=run_id, round=1,
                            parent_state=parent, **bindings, min_accepted=len(clients), local_steps=STEPS,
                            proof_scope="projection", clients=clients))
    schedules = {}
    for number in range(2, ROUNDS + 2):
        schedules[number] = args.work / f"schedule-{number}.json"
        write_json(schedules[number], dict(version="zkfedlora/decoder-schedule/v3", round=number,
                                           min_accepted=len(clients), local_steps=STEPS, clients=clients))
    chain_schedule = args.work / "chain-schedule.json"
    write_json(chain_schedule, dict(version="zkfedlora/decoder-chain/v3", rounds=[read_json(schedules[2])]))

    shared = args.work / "shared"
    shared.mkdir()
    shutil.copyfile(genesis, shared / "plan.json")
    private = args.work / "private"
    same_terminals = train_round(command, prove, args.proof_workers, model, projection, base, initial, train,
                                 read_json(genesis), shared, private / "shared", args.output, "shared")
    command("aggregate-decoder-round", vk, shared / "plan.json", shared / "submissions", shared / "result.json")

    results = {}
    for mode in MODES:
        root = args.work / mode
        root.mkdir()
        shutil.copytree(shared, root / "round-1", copy_function=os.link)
    heads, starts = {}, dict.fromkeys(MODES, initial)
    for number in range(1, ROUNDS + 1):
        for mode in MODES:
            root = args.work / mode
            directory = root / f"round-{number}"
            plan = read_json(directory / "plan.json")
            if number == 1:
                terminals = same_terminals
            else:
                if (plan["initial_adapter"], plan["parent_state"]) != heads[mode]:
                    raise RuntimeError("local steps did not start from the previously verified checkpoint")
                terminals = train_round(command, prove, args.proof_workers, model, projection, base, starts[mode], train,
                                        plan, directory, private / mode / str(number), args.output, mode)
            successor = root / f"round-{number+1}"
            successor.mkdir()
            starts[mode], row = finalize_round(command, args.local_keys, args.agg_keys, base_path, directory,
                                               private / mode / str(number), schedules[number+1], successor / "plan.json",
                                               terminals, mode)
            heads[mode] = (row["selected_adapter"], row["selected_state"])
            nll = evaluate(model, projection, starts[mode], heldout)
            losses[f"{mode}_round{number}_nll"] = nll
            row["heldout_nll"] = float(nll.mean())
            results[mode, number] = row
            append_csv(args.output / "rounds.csv", [row])
            print(f"{mode} round {number}: verified checkpoint, heldout NLL {row['heldout_nll']:.8f}", flush=True)

    if (results["factor", 1]["admission_state"] != results["gram", 1]["admission_state"] or
            heads["factor"] == heads["gram"] or
            results["factor", 1]["selected_adapter"] == results["gram", 1]["selected_adapter"]):
        raise RuntimeError("the two branches did not share round-one proofs and then diverge")
    for mode in MODES:
        command_name, inputs = ("verify-decoder-chain", (vk, genesis, chain_schedule))
        if mode == "gram":
            command_name, inputs = ("verify-aggregation-chain", (vk, agg_vk, genesis, chain_schedule, THRESHOLD))
        report, elapsed, _ = command(command_name, *inputs, args.work / mode)
        if f"ACCEPT CHAIN {ROUNDS} rounds, head round {ROUNDS} state {heads[mode][1]}" not in report:
            raise RuntimeError("independent chain audit did not accept the selected head")
        append_csv(args.output / "chain_audits.csv", [
            dict(branch=mode, rounds=ROUNDS, verified_steps=len(CLIENTS)*STEPS*ROUNDS, head_state=heads[mode][1],
                 audit_ms=elapsed, accepted=1)
        ])
    negative_checks(args, env, vk, agg_vk, schedules[2], args.work / "factor", args.work / "gram")
    append_csv(args.output / "heldout_losses.csv", [
        dict(window=i, **{name: float(values[i]) for name, values in losses.items()}) for i in range(HELDOUT)
    ])
    write_json(args.output / "environment.json", dict(
        model="roneneldan/TinyStories-1M", model_revision=MODEL_REVISION, checkpoint_sha256=checkpoint,
        dataset="roneneldan/TinyStories", data_revision=DATA_REVISION, dataset_sha256=dataset,
        dataset_file=args.dataset.name, tokenizer_sha256=sha256(args.model / "tokenizer.json"), layer=LAYER,
        width=WIDTH, rank=RANK, positions=POSITIONS, clients=CLIENTS, local_steps=STEPS, rounds=ROUNDS,
        learning_rate_q=CONFIG.learning_rate_q, heldout_windows=HELDOUT, all_client_weights=1,
        authorized_frobenius_tolerance=1 / TOLERANCE_DENOMINATOR, max_squared_residual=THRESHOLD,
        factor_rounding="nearest, ties toward positive infinity",
        gram_candidate="truncated SVD in weight space, balanced factors, then Q16",
        gomaxprocs=args.threads, proof_workers=args.proof_workers, local_vk_sha256=sha256(vk),
        gram_vk_sha256=sha256(agg_vk), executable_sha256=sha256(args.tool), numpy=np.__version__, **versions,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("tool", "local-keys", "agg-keys", "model", "dataset", "work", "output"):
        parser.add_argument(f"--{flag}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--proof-workers", type=int, default=2)
    main(parser.parse_args())
