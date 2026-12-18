"""Replay the certified seed 20261211 prefix and train across the v_proj 4 -> 5 transition.

Run with TOOLCHAIN WORK OUTPUT [R3_R4_WORK]. Supply R3_R4_WORK to extend through R8. TOOLCHAIN contains the paired-prefix and rank-lift
audit directories, switch4 and switch5 (same projection build tags except rank),
switch-local5 (setup-projection linked with rank-lift-audit-4/base.json) and
switch-agg5 (setup-aggregation-error low-rank 4 in switch5).
"""
import json
import os
import shutil
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path

from .decoder_rank_bench import verify_failure
from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .decoder_smoke import flatten
from .phase5_bench import append_csv, profiled_child
from .resident_prover import resident_decoder_prover
from .statement import StepContext
from .tinystories_aggregation_loop import THRESHOLD, finalize_round
from .tinystories_alignment_replication import aggregate
from .tinystories_federated_bench import adapter_from_json, encoded, read_json
from .tinystories_joint_projection import LAYERS, joint_inputs, joint_nll, joint_terminals
from .tinystories_joint_projection_audit import run_proofs
from .tinystories_projection_bench import projection_witness
from .tinystories_rank_lift import lift_value_target


def run(root, work, output, resume=None):
    work.mkdir()
    output.mkdir()
    seed = 20261211
    prefix = root / "joint-projection-paired-proof"
    lift = root / "rank-lift-audit-4"
    model_dir = root / "tiny-stories-1m"
    source = Path(__file__).resolve().parents[1] / "experiments/results/tinystories_alignment_long_horizon"
    env = dict(os.environ, GOMAXPROCS="8", ZKFED_ROUND_VERIFY_WORKERS="2", ZKFED_ROUND_REUSE_PARAMETERS="1")
    keys = dict(out_proj=root / "closing-real-keys/linked", v_proj=root / "joint-value-keys")
    gram = root / "aggregation-closed-loop/gram-keys"
    tools = dict.fromkeys(LAYERS, root / "switch4")
    ranks = dict.fromkeys(LAYERS, 4)
    adapters = {}

    def command(name, *args):
        return profiled_child([str(tools[name]), *map(str, args)], env)

    def directory(name, n):
        return work / name / f"round-{n}"

    for name in LAYERS:
        chain = prefix / "chains" / name
        previous = chain / "round-2"
        vk = keys[name] / "vk.bin"
        report = command(name, "verify-aggregation-chain", vk, gram / "vk.bin", chain / "round-1/plan.json",
                         prefix / "chain-schedule.json", THRESHOLD, chain)[0]
        if "ACCEPT CHAIN 2 rounds" not in report:
            raise RuntimeError(report)
        current = directory(name, 3)
        current.mkdir(parents=True)
        command(name, "plan-next-aggregation-round", vk, gram / "vk.bin", previous / "plan.json", previous,
                prefix / "schedule-3.json", THRESHOLD, current / "plan.json")
        adapters[name] = adapter_from_json(read_json(previous / "candidate.json"))
    v = directory("v_proj", 3)
    if read_json(v / "plan.json") != read_json(lift / "plan.json"):
        raise RuntimeError("lift did not extend the verified prefix")
    shutil.copytree(lift / "submissions", v / "submissions")
    for src, dst in (("result.json", "result.json"), ("lift-plan.json", "aggregation-plan.json"),
                     ("lift-proof.bin", "aggregation-proof.bin"), ("lift-candidate.json", "candidate.json")):
        shutil.copyfile(lift / src, v / dst)

    if resume:
        # Re-derive both successor plans from the verified prefix, never trust a saved R5 plan.
        for number in (3, 4):
            for name in LAYERS:
                previous = resume / name / f"round-{number}"
                current = directory(name, number)
                if read_json(previous / "plan.json") != read_json(current / "plan.json"):
                    raise RuntimeError("disconnected prefix")
                value = name == "v_proj"
                lifted = value and number == 3
                if value and number == 4:
                    tools[name], keys[name], ranks[name] = root / "switch5", root / "switch-local5", 5
                agg = (root / "rank-lift-keys-5" if lifted else root / "switch-agg5") if value else gram
                schedule = work / f"schedule-{number+1}.json"
                write_json(schedule, dict(read_json(prefix / "schedule-3.json"), round=number+1))
                successor = directory(name, number+1)
                successor.mkdir()
                command(name, "plan-next-lifted-round" if lifted else "plan-next-aggregation-round",
                        keys[name] / "vk.bin", agg / "vk.bin", current / "plan.json", previous,
                        schedule, THRESHOLD, successor / "plan.json")
                adapters[name] = adapter_from_json(read_json(previous / "candidate.json"), rank=5 if value else 4)
    for number in (range(5, 9) if resume else (3, 4)):
        if number == 4:
            ranks["v_proj"] = 5
            tools["v_proj"] = root / "switch5"
            keys["v_proj"] = root / "switch-local5"
        model, projections, bases, draws, heldout, _ = joint_inputs(
            model_dir, model_dir / "TinyStoriesV2-GPT4-valid.txt", source, 4, ranks=ranks)
        directories = {n: directory(n, number) for n in LAYERS}
        plans = {n: read_json(d / "plan.json") for n, d in directories.items()}
        shared = plans["v_proj"]["run_id"]
        schedule = work / f"schedule-{number+1}.json"
        write_json(schedule, dict(read_json(prefix / "schedule-3.json"), round=number+1))
        active = ["out_proj"] if number == 3 else LAYERS
        tasks = []
        for name in LAYERS:
            d = directories[name]
            write_json(d / "base.json", flatten(bases[name]))
            write_json(d / "start.json", encoded(adapters[name]))
            bindings = json.loads(command(name, "projection-round-bindings", d / "base.json", d / "start.json")[0])
            if plans[name]["run_id"] != shared or not bindings.items() <= plans[name].items():
                raise RuntimeError("wrong checkpoint or run")
            directory(name, number+1).mkdir()

        def observe(name, client, step, loss, start, x, g, result):
            if name not in active:
                saved = v / f"submissions/client-{client}/step-{step}/adapter.json"
                if read_json(saved) != encoded(result.updated):
                    raise RuntimeError("replayed value steps differ")
                return
            relative = Path(f"client-{client}") / f"step-{step}"
            private = work / "private" / name / f"round-{number}" / relative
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
        results = {n: aggregate("aligned", terminals[n])[:2] for n in LAYERS}
        if number == 3:
            results["v_proj"] = lift_value_target(terminals["v_proj"], 4)
            if encoded(results["v_proj"][0]) != read_json(v / "candidate.json"):
                raise RuntimeError("lifted candidate differs")
            arguments = [keys["v_proj"] / "vk.bin", root / "rank-lift-keys-5/vk.bin", v / "plan.json", v,
                         schedule, THRESHOLD]
            verify_failure(list(map(str, [tools["v_proj"], "plan-next-aggregation-round", *arguments,
                                          work / "unexpected.json"])), env, "fixed-rank chain")
            command("v_proj", "plan-next-lifted-round", *arguments, directory("v_proj", 4) / "plan.json")
        print(number, {n: r[1]/THRESHOLD for n, r in results.items()}, flush=True)
        with ExitStack() as stack:
            workers = {n: [stack.enter_context(resident_decoder_prover(
                tools[n], keys[n], env=dict(env, GOMAXPROCS=str(8//len(active))), projection=True))]
                       for n in active}
            run_proofs(workers, tasks, output)
        for name in LAYERS:
            d = directories[name]
            agg = gram if ranks[name] == 4 else root / "switch-agg5"
            next_plan = directory(name, number+1) / "plan.json"
            candidate, squared = results[name]
            if name in active:
                _, receipt = finalize_round(
                    partial(command, name), keys[name], agg, d / "base.json", d, d / "private", schedule,
                    next_plan, terminals[name], "gram", candidate_builder=lambda *_: encoded(candidate), rank=ranks[name])
                if receipt["raw_squared_residual"] != squared:
                    raise RuntimeError("certified error mismatch")
            else:
                agg = root / "rank-lift-keys-5"
            adapters[name] = candidate
            append_csv(output / "transitions.csv", [dict(
                seed=seed, round=number, layer=name, input_rank=ranks[name], output_rank=candidate.a.shape[0],
                squared=squared, aggregation_ms=receipt["aggregation_proof_ms"] if name in active else "", threshold=THRESHOLD, local_steps=8, reused=int(name not in active),
                initial=plans[name]["initial_adapter"], successor=read_json(next_plan)["initial_adapter"],
                parent=read_json(next_plan)["parent_state"], local_vk=sha256(keys[name] / "vk.bin"),
                agg_vk=sha256(agg / "vk.bin"), proof_bytes=(d / "aggregation-proof.bin").stat().st_size)])
    write_json(output / "evaluation.json", dict(seed=seed, round=number, heldout=len(heldout),
                                               nll=joint_nll(model, projections, adapters, heldout)))


if __name__ == "__main__":
    run(*(Path(p).resolve() for p in sys.argv[1:]))
