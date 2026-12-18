"""Certify lifted server candidates against admitted value-projection updates."""

import argparse
import copy
import json
import math
import os
from contextlib import ExitStack
from pathlib import Path

from .aggregation_error_bench import CONFIG
from .decoder_rank_bench import verify_failure
from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .decoder_smoke import flatten
from .phase5_bench import append_csv, profiled_child
from .resident_prover import resident_decoder_prover
from .statement import StepContext
from .tinystories_aggregation_loop import CLIENTS, DENOMINATOR, STEPS, THRESHOLD, WEIGHTS
from .tinystories_alignment_long_horizon import csv_rows
from .tinystories_federated_bench import adapter_from_json, encoded, read_json
from .tinystories_joint_projection import LAYERS, joint_initial, joint_inputs, joint_terminals, simulate
from .tinystories_joint_projection_audit import canonical_hash, run_proofs
from .tinystories_projection_bench import projection_witness
from .tinystories_rank_lift import lift_value_target
from .tinystories_value_rank import RANKS
from .tinystories_alignment_replication import aggregate


def rederive_prefix_plan(args, command, number, start):
    source = args.certified_prefix
    root = source / "chains"
    chain_schedule = source / "chain-schedule.json"
    for name in LAYERS:
        keys = args.local_keys if name == "v_proj" else args.out_local_keys
        directory = root / name
        report, _, _ = command("verify-aggregation-chain", keys / "vk.bin", args.old_agg_keys / "vk.bin",
                               directory / "round-1/plan.json", chain_schedule, THRESHOLD, directory)
        if f"ACCEPT CHAIN {number-1} rounds" not in report:
            raise RuntimeError(f"unexpected authorized prefix length for {name}")
        previous = directory / f"round-{number-1}"
        if adapter_from_json(read_json(previous / "candidate.json")) != start[name]:
            raise RuntimeError("the training start differs from the certified joint prefix")
    previous = root / "v_proj" / f"round-{number-1}"
    recorded = read_json(root / "v_proj" / f"round-{number}" / "plan.json")
    regenerated = args.work / "authorized-next.json"
    command("plan-next-aggregation-round", args.local_keys / "vk.bin", args.old_agg_keys / "vk.bin",
            previous / "plan.json", previous, source / f"schedule-{number}.json", THRESHOLD, regenerated)
    if read_json(regenerated) != recorded:
        raise RuntimeError("the saved rank-lift training plan differs from the independently authorized plan")
    return recorded


def run(args):
    if not 1 <= args.workers <= args.threads:
        raise ValueError("expected at least one thread per proof worker")
    if args.certified_prefix and (args.client_rank != 4 or args.out_local_keys is None):
        raise ValueError("the original rank-four prefix audit requires both local verification keys")
    args.work.mkdir()
    args.output.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads), "ZKFED_ROUND_VERIFY_WORKERS": "2",
           "ZKFED_ROUND_REUSE_PARAMETERS": "1"}
    worker_env = {**env, "GOMAXPROCS": str(args.threads // args.workers)}

    def command(*values):
        return profiled_child([str(args.tool), *map(str, values)], env)

    rank = args.client_rank
    ranks = RANKS if rank == RANKS["v_proj"] else dict.fromkeys(LAYERS, rank)
    model, projections, bases, draws, heldout, authority = joint_inputs(
        args.model, args.dataset, args.source, args.threads, ranks=ranks,
    )
    failed = [r for r in csv_rows(args.baseline / "per_split.csv")
              if r["variant"] == "aligned" and int(r["v_proj_squared_residual"]) > THRESHOLD]
    chosen = min(failed, key=lambda r: (int(r["seed"]), int(r["round"])))
    seed, number = int(chosen["seed"]), int(chosen["round"])
    adapters = joint_initial(seed, projections)
    if number > 1:
        _, trace = simulate(model, projections, bases, seed, draws[seed], heldout,
                            modes=("aligned",), rounds=number-1)
        adapters = trace[-1][1]
    v_base, v_start = args.work / "base.json", args.work / "initial.json"
    write_json(v_base, flatten(bases["v_proj"]))
    write_json(v_start, encoded(adapters["v_proj"]))
    bindings = json.loads(command("projection-round-bindings", v_base, v_start)[0])
    if args.certified_prefix:
        plan = rederive_prefix_plan(args, command, number, adapters)
        if any(plan[key] != value for key, value in bindings.items()):
            raise RuntimeError("the authorized prefix does not bind the numerical value checkpoint")
    else:
        domain = dict(
            seed=seed, round=number, rank=rank, **bindings, checkpoint=authority["checkpoint_sha256"],
            windows=authority["source_windows_sha256"], local_vk=sha256(args.local_keys / "vk.bin"),
        )
        run_id = canonical_hash(["rank-lift-audit/v1", domain])
        plan = dict(
            version="zkfedlora/decoder-round/v3", round=number, run_id=run_id, **bindings,
            parent_state=canonical_hash(["rank-lift-audit-parent/v1", run_id]),
            min_accepted=len(CLIENTS), local_steps=STEPS, proof_scope="projection",
            clients=[dict(client_id=client, dataset_root="", slot=0) for client in CLIENTS],
        )
    plan_path = args.work / "plan.json"
    write_json(plan_path, plan)
    tasks = []

    def observe(name, client, step, loss, start, x, g, result):
        if name != "v_proj":
            return
        suffix = Path(f"client-{client}") / f"step-{step}"
        local, public = args.work / "private" / suffix, args.work / "submissions" / suffix
        local.mkdir(parents=True)
        public.mkdir(parents=True)
        context, witness = local / "context.bin", local / "witness.json"
        statement, bundle = public / "statement.bin", public / "decoder.bin"
        context.write_bytes(StepContext(bytes.fromhex(plan["run_id"]), number, client, step,
                                        bytes.fromhex(plan["parent_state"])).encode())
        write_json(witness, projection_witness(bases[name], start, x, g, result))
        write_json(public / "adapter.json", encoded(result.updated))
        command("projection-statement", context, witness, statement)
        tasks.append((statement, witness, bundle, dict(
            layer=name, seed=seed, round=number, client=client, step=step, dense_reference_equal=1,
        )))

    terminals = joint_terminals(model, projections, bases, adapters, draws[seed], number, observe=observe)["v_proj"]
    before, old_squared, _ = aggregate("aligned", terminals)
    lifted, new_squared = lift_value_target(terminals, rank)
    if old_squared != int(chosen["v_proj_squared_residual"]) or not new_squared <= THRESHOLD < old_squared:
        raise RuntimeError("the lifted candidate did not repair the original fixed target")
    with ExitStack() as stack:
        lane = [stack.enter_context(resident_decoder_prover(args.tool, args.local_keys, env=worker_env, projection=True))
                for _ in range(args.workers)]
        run_proofs({"v_proj": lane}, tasks, args.output)
    vk = args.local_keys / "vk.bin"
    receipt = args.work / "result.json"
    submissions = args.work / "submissions"
    command("aggregate-decoder-round", vk, plan_path, submissions, receipt)
    report, _, _ = command("verify-decoder-round", vk, plan_path, submissions, receipt)
    if f"ACCEPT ROUND {number}" not in report:
        raise RuntimeError("fixed-rank client update receipt failed re-verification")
    admission = read_json(receipt)
    if [c["client_id"] for c in admission["accepted"]] != list(CLIENTS) or admission["rejected"]:
        raise RuntimeError("rank-lift proof is missing a client admission")

    old_plan, new_plan, proof = (args.work / name for name in ("fixed-plan.json", "lift-plan.json", "lift-proof.bin"))
    old_candidate, candidate = args.work / "fixed-candidate.json", args.work / "lift-candidate.json"
    old_witness, witness = args.work / "fixed-witness.json", args.work / "lift-witness.json"
    for output_path, witness_path, output_plan, value in (
        (old_candidate, old_witness, old_plan, before), (candidate, witness, new_plan, lifted),
    ):
        payload = encoded(value)
        write_json(output_path, payload)
        write_json(witness_path, dict(clients=list(map(encoded, terminals)), candidate=payload))
        command("plan-aggregation-error", receipt, output_path, *WEIGHTS, THRESHOLD, output_plan)
    _, prove_ms, _ = command("prove-aggregation-error", args.lift_keys, new_plan, witness, proof)
    lift_vk = args.lift_keys / "vk.bin"
    verified, verify_ms, _ = command("verify-aggregation-error", lift_vk, receipt, new_plan, candidate, proof)
    if f"ACCEPT AGGREGATION ERROR {admission['state_digest']} threshold={THRESHOLD}" not in verified:
        raise RuntimeError("unexpected mixed-rank certificate verification")
    spec = read_json(new_plan)
    if spec["output_rank"] != rank+1 or spec["clients"] != read_json(old_plan)["clients"]:
        raise RuntimeError("rank lift did not preserve the source update commitments")
    mutated = args.work / "mutated-candidate.json"
    wrong = copy.deepcopy(encoded(lifted))
    wrong["a"][0] += 1
    write_json(mutated, wrong)
    for label, params, expected in (
        ("fixed_rank_error_above_threshold",
         ("prove-aggregation-error", args.old_agg_keys, old_plan, old_witness, args.work / "unexpected-proof.bin"), "constraint"),
        ("lifted_proof_at_legacy_key",
         ("verify-aggregation-error", args.old_agg_keys / "vk.bin", receipt, new_plan, candidate, proof), "invalid aggregation error proof"),
        ("different_lifted_candidate",
         ("verify-aggregation-error", lift_vk, receipt, new_plan, mutated, proof), "published adapter differs"),
    ):
        verify_failure([str(args.tool), *map(str, params)], env, expected)
        append_csv(args.output / "negative_checks.csv", [dict(client_rank=rank, case=label, rejected=1)])
    append_csv(args.output / "certificates.csv", [dict(
        seed=seed, round=number, client_rank=rank, output_rank=rank+1,
        authorization="certified_prefix" if args.certified_prefix else "standalone_round",
        original_squared=old_squared, lifted_squared=new_squared,
        original_error=math.sqrt(old_squared)/DENOMINATOR, lifted_error=math.sqrt(new_squared)/DENOMINATOR,
        admitted_clients=len(admission["accepted"]), local_proofs=len(tasks), receipt=admission["state_digest"],
        output_digest=spec["candidate_digest"], proof_bytes=proof.stat().st_size, prove_ms=prove_ms, verify_ms=verify_ms,
        local_vk_sha256=sha256(vk), lift_vk_sha256=sha256(lift_vk), accepted=1,
    )])
    print(f"Rank {rank}→{rank+1} certificate accepted for seed {seed}, round {number}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("tool", "model", "dataset", "source", "baseline", "local-keys", "old-agg-keys", "lift-keys", "work", "output"):
        parser.add_argument(f"--{flag}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--client-rank", type=int, choices=(4, 8), required=True)
    parser.add_argument("--certified-prefix", type=lambda path: Path(path).resolve())
    parser.add_argument("--out-local-keys", type=lambda path: Path(path).resolve())
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1)
    run(parser.parse_args())
