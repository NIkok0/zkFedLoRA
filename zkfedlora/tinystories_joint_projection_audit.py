"""Audit the projection-local proofs and checkpoints of one joint training draw."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import perf_counter

from .decoder_rank_bench import verify_failure
from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .decoder_smoke import flatten
from .phase5_bench import append_csv, profiled_child
from .resident_prover import resident_decoder_prover
from .statement import StepContext
from .tinystories_aggregation_loop import CLIENTS, RANK, STEPS, THRESHOLD, WEIGHTS, finalize_round, weight_sum
from .tinystories_alignment_long_horizon import csv_rows
from .tinystories_federated_bench import encoded, read_json
from .tinystories_joint_projection import (
    AUDIT_ROUNDS, LAYERS, joint_initial, joint_inputs, joint_nll, joint_terminals, simulate,
)
from .tinystories_projection_bench import projection_witness


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def genesis_for(name, shared, bindings, options):
    return dict(
        version="zkfedlora/decoder-round/v3", run_id=shared, round=1,
        parent_state=canonical_hash(["joint-projection-genesis/v1", shared, name]),
        **bindings, **options, proof_scope="projection",
    )


def checkpoint(round_number, shared, plans):
    if any(plan["run_id"] != shared or plan["round"] != round_number for plan in plans.values()):
        raise RuntimeError("layer plans have different joint contexts or round numbers")
    return canonical_hash(["joint-projection-checkpoint/v1", shared, round_number, {
        layer: [plan["parent_state"], plan["initial_adapter"], plan["frozen_base"]] for layer, plan in plans.items()
    }])


def run_proofs(workers, tasks, output):
    def stripe(worker, group):
        done = []
        for statement, witness, bundle, record in group:
            start = perf_counter()
            worker.prove(statement, witness, None, bundle)
            done.append({**record, "resident_prove_ms": (perf_counter()-start)*1000, "bundle_bytes": bundle.stat().st_size})
            print(f"{record['layer']} round {record['round']}, client {record['client']} step {record['step']}: proved",
                  flush=True)
        return done

    with ThreadPoolExecutor(max_workers=sum(map(len, workers.values()))) as executor:
        jobs = []
        for name, lane in workers.items():
            layer_tasks = [task for task in tasks if task[3]["layer"] == name]
            jobs.extend(executor.submit(stripe, worker, layer_tasks[i::len(lane)]) for i, worker in enumerate(lane))
        rows = [row for job in jobs for row in job.result()]
    append_csv(output / "client_steps.csv", sorted(rows, key=lambda r: (r["client"], r["step"], r["layer"])))


def reject_projection_replays(tool, vk, agg_vk, root, output, env, *, mixed_rank):
    out, value = (root / name / "round-1" for name in LAYERS)
    local_reason = "local_step_0_invalid_statement" if mixed_rank else "local_step_0_unauthorized_statement"
    for case, args_list, reason in (
        ("value_local_proof_replayed_as_out", ("verify-decoder-round", vk, out / "plan.json", value / "submissions",
                                              out / "result.json"), local_reason),
        ("value_certificate_replayed_as_out", ("verify-aggregation-error", agg_vk, out / "result.json",
            out / "aggregation-plan.json", out / "candidate.json", value / "aggregation-proof.bin"),
         "invalid aggregation error proof"),
    ):
        verify_failure([str(tool), *map(str, args_list)], env, reason)
        append_csv(output / "negative_checks.csv", [dict(case=case, rejected=1)])


def run(args, *, variant="aligned"):
    worker_count = args.proof_workers * len(LAYERS)
    if not 1 <= args.proof_workers or worker_count > args.threads:
        raise ValueError("expected at least one thread per worker across both projections")
    args.work.mkdir()
    args.output.mkdir()
    command_env = {**os.environ, "GOMAXPROCS": str(args.threads), "ZKFED_ROUND_VERIFY_WORKERS": "2",
                   "ZKFED_ROUND_REUSE_PARAMETERS": "1"}
    proof_env = {**command_env, "GOMAXPROCS": str(args.threads // worker_count)}
    tools = dict(out_proj=args.tool, v_proj=args.value_tool or args.tool)
    aggregation_keys = dict(out_proj=args.agg_keys, v_proj=args.value_agg_keys or args.agg_keys)
    aggregation_vks = {name: directory / "vk.bin" for name, directory in aggregation_keys.items()}

    def command(layer, name, *values):
        return profiled_child([str(tools[layer]), name, *map(str, values)], command_env)

    numeric_path = args.numeric / "environment.json"
    numeric = read_json(numeric_path) if numeric_path.exists() else {}
    ranks = numeric.get("projection_ranks", dict.fromkeys(LAYERS, RANK))
    rounds = numeric.get("audit_rounds", AUDIT_ROUNDS)
    if ranks["v_proj"] != ranks["out_proj"] and (args.value_tool is None or args.value_agg_keys is None):
        raise ValueError("mixed rank requires a separate value prover and aggregation key")
    model, projections, bases, draws, heldout, metadata = joint_inputs(
        args.model, args.dataset, args.source, args.threads, ranks=ranks,
    )
    rows = csv_rows(args.numeric / "per_split.csv")
    bounded = {(int(row["seed"]), int(row["round"])) for row in rows
               if row["variant"] == variant and row["within_original_bound"] == "1"}
    eligible = [seed for seed in draws if all((seed, n) in bounded for n in range(1, rounds+1))]
    if not eligible:
        raise RuntimeError("no completed numerical draw satisfies the fixed proof bound")
    seed = numeric.get("audit_seed", min(eligible))
    if seed not in eligible:
        raise RuntimeError("the selected audit seed does not satisfy the fixed error gate")
    observed = {row["round"]: row for row in rows if int(row["seed"]) == seed and row["variant"] == variant}
    points, ref = simulate(model, projections, bases, seed, draws[seed], heldout, modes=(variant,), rounds=rounds, reference_mode=variant)
    if len(ref) != rounds:
        raise RuntimeError("incomplete proof workload")
    for row in points:
        expected = observed[str(row["round"])]
        if (abs(float(expected["heldout_nll"])-row["heldout_nll"]) > 1e-12 or not row["within_original_bound"] or
                any(int(expected[f"{name}_squared_residual"]) != row[f"{name}_squared_residual"] for name in LAYERS)):
            raise RuntimeError("proof workload differs from the measured paired experiment")

    adapters = joint_initial(seed, projections)
    root = args.work / "chains"
    local_bases, bindings = {}, {}
    clients = [dict(client_id=client, dataset_root="", slot=0) for client in CLIENTS]
    options = dict(min_accepted=len(clients), local_steps=STEPS, clients=clients)
    for name in LAYERS:
        directory = root / name
        directory.mkdir(parents=True)
        local_bases[name] = directory / "base.json"
        write_json(local_bases[name], flatten(bases[name]))
        initial = directory / "initial.json"
        write_json(initial, encoded(adapters[name]))
        bindings[name] = json.loads(command(name, "projection-round-bindings", local_bases[name], initial)[0])
        for number in range(1, rounds+2):
            (directory / f"round-{number}").mkdir()
    value_keys = args.value_keys or args.work / "value-keys"
    if args.value_keys is None:
        command("v_proj", "setup-projection", value_keys, "linked", local_bases["v_proj"])
    keys = dict(out_proj=args.local_keys, v_proj=value_keys)
    local_vks = {name: key / "vk.bin" for name, key in keys.items()}
    if sha256(local_vks["out_proj"]) == sha256(local_vks["v_proj"]):
        raise RuntimeError("the two fixed-base projections require distinct verification keys")
    domain = dict(
        version="joint-projection/v1", seed=seed, rounds=rounds, max_squared_residual=THRESHOLD,
        checkpoint_sha256=metadata["checkpoint_sha256"], dataset_sha256=metadata["dataset_sha256"],
        source_windows_sha256=metadata["source_windows_sha256"],
        local_vk_sha256={name: sha256(vk) for name, vk in local_vks.items()},
        gram_vk_sha256={name: sha256(vk) for name, vk in aggregation_vks.items()}, projection_ranks=ranks,
        layer_bindings=bindings, **options,
    )
    if variant != "aligned":
        domain["variant"] = variant
    shared = canonical_hash(domain)
    for name in LAYERS:
        write_json(root / name / "round-1/plan.json", genesis_for(name, shared, bindings[name], options))
    schedules = [dict(version="zkfedlora/decoder-schedule/v3", round=n, **options) for n in range(2, rounds+2)]
    chain = args.work / "chain-schedule.json"
    write_json(chain, dict(version="zkfedlora/decoder-chain/v3", rounds=schedules[:-1]))
    write_json(args.output / "proof_domain.json", {
        **domain, "joint_run_id": shared, "executable_sha256": {name: sha256(tool) for name, tool in tools.items()},
        "proof_workers_per_layer": args.proof_workers,
    })
    committed = checkpoint(1, shared, {name: read_json(root / name / "round-1/plan.json") for name in LAYERS})

    with ExitStack() as stack:
        workers = {name: [stack.enter_context(resident_decoder_prover(tools[name], keys[name], env=proof_env, projection=True))
                          for _ in range(args.proof_workers)] for name in LAYERS}
        for number, (expected_terminals, expected_adapters, expected_nll, choices) in enumerate(ref, 1):
            directories = {name: root / name / f"round-{number}" for name in LAYERS}
            plans = {name: read_json(directory / "plan.json") for name, directory in directories.items()}
            if checkpoint(number, shared, plans) != committed:
                raise RuntimeError("joint training is missing a verified previous checkpoint")
            tasks = []

            def observe(name, client, step, loss, start, x, g, result):
                relative = Path(f"client-{client}") / f"step-{step}"
                private = args.work / "private" / name / f"round-{number}" / relative
                public = directories[name] / "submissions" / relative
                private.mkdir(parents=True)
                public.mkdir(parents=True)
                context, witness = private / "context.bin", private / "witness.json"
                statement, bundle = public / "statement.bin", public / "decoder.bin"
                parent = bytes.fromhex(plans[name]["parent_state"])
                context.write_bytes(StepContext(bytes.fromhex(shared), number, client, step, parent).encode())
                write_json(witness, projection_witness(bases[name], start, x, g, result))
                write_json(public / "adapter.json", encoded(result.updated))
                command(name, "projection-statement", context, witness, statement)
                tasks.append((statement, witness, bundle, dict(
                    seed=seed, round=number, layer=name, client=client, step=step, shared_backward_loss=loss,
                    dense_reference_equal=1,
                )))

            terminals = joint_terminals(model, projections, bases, adapters, draws[seed], number, observe=observe)
            if terminals != expected_terminals:
                raise RuntimeError("proving did not reproduce both sets of joint local updates")
            run_proofs(workers, tasks, args.output)
            schedule = args.work / f"schedule-{number+1}.json"
            write_json(schedule, schedules[number-1])
            next_adapters, receipts, next_plans = {}, {}, {}
            for name in LAYERS:
                next_plan = root / name / f"round-{number+1}/plan.json"
                expected_target = weight_sum(terminals[name])

                def builder(target, weights, rank):
                    if target != expected_target or weights != WEIGHTS or rank != ranks[name]:
                        raise RuntimeError("the aggregation witness does not match its projection")
                    return encoded(expected_adapters[name])

                next_adapters[name], receipt = finalize_round(
                    partial(command, name), keys[name], aggregation_keys[name], local_bases[name], directories[name],
                    args.work / "private" / name / f"round-{number}", schedule, next_plan, terminals[name],
                    "gram", candidate_builder=builder, rank=ranks[name],
                )
                if receipt["raw_squared_residual"] != choices[name][1]:
                    raise RuntimeError("the proven residual differs from the numerical trace")
                receipts[name] = receipt
                next_plans[name] = read_json(next_plan)
            if next_adapters != expected_adapters or abs(joint_nll(model, projections, next_adapters, heldout) - expected_nll) > 1e-12:
                raise RuntimeError("the two certified outputs do not match the numerical checkpoint")
            successor = checkpoint(number+1, shared, next_plans)
            append_csv(args.output / "verified_rounds.csv", [
                {**receipts[name], "layer": name, "seed": seed, "joint_nll": expected_nll,
                 "joint_start": committed, "joint_next": successor} for name in LAYERS
            ])
            committed, adapters = successor, next_adapters

    for name in LAYERS:
        directory = root / name
        genesis = directory / "round-1/plan.json"
        if read_json(genesis) != genesis_for(name, shared, domain["layer_bindings"][name], options):
            raise RuntimeError("projection genesis differs from the trusted joint manifest")
        report, elapsed, _ = command(name, "verify-aggregation-chain", local_vks[name], aggregation_vks[name],
                                     genesis, chain, THRESHOLD, directory)
        head = receipts[name]["selected_state"]
        if f"ACCEPT CHAIN {rounds} rounds, head round {rounds} state {head}" not in report:
            raise RuntimeError("independent projection audit did not reach the joint head")
        append_csv(args.output / "chain_audit.csv", [dict(
            layer=name, seed=seed, rounds=rounds, head=head, run_id=shared, joint_head=committed, audit_ms=elapsed, accepted=1,
        )])
    reject_projection_replays(args.tool, local_vks["out_proj"], aggregation_vks["out_proj"], root, args.output,
                              command_env, mixed_rank=ranks["v_proj"] != ranks["out_proj"])
    print(f"Accepted both projection chains, joint head {committed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("tool", "local-keys", "agg-keys", "model", "dataset", "source", "numeric", "work", "output"):
        parser.add_argument(f"--{flag}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--value-keys", type=lambda path: Path(path).resolve(),
                        help="reuse a setup already generated from the frozen value projection")
    parser.add_argument("--value-tool", type=lambda path: Path(path).resolve())
    parser.add_argument("--value-agg-keys", type=lambda path: Path(path).resolve())
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--proof-workers", type=int, default=1)
    run(parser.parse_args())
