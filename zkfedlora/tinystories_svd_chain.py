"""Run the TinyStories Adaptive SVD chain with the transition toolchain."""
import json
import os
from contextlib import ExitStack
from functools import partial
from pathlib import Path

from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .decoder_smoke import flatten
from .phase5_bench import append_csv, profiled_child
from .resident_prover import resident_decoder_prover
from .statement import StepContext
from .tinystories_aggregation_loop import CLIENTS, STEPS, THRESHOLD, finalize_round
from .tinystories_alignment_replication import aggregate
from .tinystories_joint_projection import LAYERS, joint_initial, joint_inputs, joint_nll, joint_terminals
from .tinystories_projection_bench import projection_witness
from .tinystories_adaptive import ROOT
from .tinystories_alignment_long_horizon import csv_rows
from .tinystories_federated_bench import encoded, read_json
from .tinystories_joint_projection_audit import canonical_hash, genesis_for, run_proofs

SEED = 20261214
TRACE = ROOT / "results/tinystories_adaptive/adaptive_svd.csv"
MINIMUM_VERSION = "adaptive-svd/mandatory-minimum/v2"


def policy(root, minimum=False):
    local = {"out4": "closing-real-keys/linked", "v4": "joint-value-keys", "v5": "switch-local5"}
    gram = {"4-4": "aggregation-closed-loop/gram-keys", "4-5": "rank-lift-keys-5", "5-5": "switch-agg5"}
    if minimum:
        gram["4-5"] = "min-keys"
    return {k: root/v for k, v in {**local, **gram}.items()}


def require_minimum_domain(domain):
    # Anchor this experiment independently of all files in the supplied run.
    reference = read_json(ROOT/"results/tinystories_svd_chain/domain.json")
    pinned, = {r["vk_sha256"] for r in csv_rows(ROOT/"results/tinystories_minimum_rank/timings.csv")
               if r["joint"] == "1"}
    reference["version"] = MINIMUM_VERSION
    reference["keys"]["4-5"] = pinned
    if canonical_hash(domain) != canonical_hash(reference):
        raise ValueError("wrong minimum-rank domain or verification key")


def run(root, work, output, *, minimum=False):
    work.mkdir()
    output.mkdir()
    keys = policy(root, minimum)
    seed = SEED
    env = dict(os.environ, GOMAXPROCS="8", ZKFED_ROUND_VERIFY_WORKERS="2", ZKFED_ROUND_REUSE_PARAMETERS="1")
    trace = [r for r in csv_rows(TRACE) if int(r["seed"]) == seed]
    if [int(r["round"]) for r in trace] != list(range(1, 9)):
        raise ValueError("incomplete trace")
    model_dir = root / "tiny-stories-1m"

    def load(rank):
        return joint_inputs(model_dir, model_dir/"TinyStoriesV2-GPT4-valid.txt",
                            ROOT/"results/tinystories_alignment_long_horizon", 2, ranks=dict(out_proj=4, v_proj=rank))

    model, projections, bases, draws, heldout, metadata = load(4)
    adapters = joint_initial(seed)

    def invoke(rank, *args):
        tool = root/"minimum" if minimum and rank == 4 else root/f"switch{rank}"
        return profiled_child([str(tool), *map(str, args)], env)

    def directory(name, number):
        return work/name/f"round-{number}"

    bindings = {}
    for name in LAYERS:
        (work/name).mkdir()
        write_json(work/name/"base.json", flatten(bases[name]))
        write_json(work/name/"initial.json", encoded(adapters[name]))
        bindings[name] = json.loads(invoke(4, "projection-round-bindings", work/name/"base.json",
                                          work/name/"initial.json")[0])
        for number in range(1, 10):
            directory(name, number).mkdir()
    options = dict(clients=[dict(client_id=c, dataset_root="", slot=0) for c in CLIENTS],
                   min_accepted=len(CLIENTS), local_steps=STEPS)
    domain = dict(version=MINIMUM_VERSION if minimum else "adaptive-svd/v1", seed=seed, rounds=8, threshold=THRESHOLD,
                  trace=sha256(TRACE), options=options, bindings=bindings,
                  keys={k: sha256(path/"vk.bin") for k, path in keys.items()},
                  **{k: metadata[k] for k in ("checkpoint_sha256", "dataset_sha256", "source_windows_sha256")})
    if minimum:
        require_minimum_domain(domain)
    shared = canonical_hash(domain)
    write_json(output/"domain.json", domain)
    plans = {n: genesis_for(n, shared, bindings[n], options) for n in LAYERS}
    for n in LAYERS:
        write_json(directory(n, 1)/"plan.json", plans[n])

    with ExitStack() as stack:
        pool = {}
        for number, row in enumerate(trace, 1):
            directories = {n: directory(n, number) for n in LAYERS}
            ranks = {n: adapters[n].a.shape[0] for n in LAYERS}

            def command(name, *args):
                return invoke(ranks[name], *args)

            tasks = []

            def observe(name, client, step, loss, start, x, g, result):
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
            before = aggregate("balanced", terminals["v_proj"])[1]
            lift = before > THRESHOLD
            if (before != int(row["pre_lift_squared"]) or ranks["v_proj"] != int(row["v_input"])
                    or ranks["v_proj"]+lift != int(row["v_output"])):
                raise RuntimeError("unexpected lift decision")
            labels = dict(out_proj="out4", v_proj=f"v{ranks['v_proj']}")
            for name, label in labels.items():
                if label not in pool:
                    pool[label] = [stack.enter_context(resident_decoder_prover(
                        root/f"switch{ranks[name]}", keys[label], env=dict(env, GOMAXPROCS="4"), projection=True))]
            run_proofs({n: pool[labels[n]] for n in LAYERS}, tasks, output)
            schedule = work/f"schedule-{number+1}.json"
            write_json(schedule, dict(version="zkfedlora/decoder-schedule/v3", round=number+1, **options))
            receipts = []
            for name in LAYERS:
                source = ranks[name]
                target = source + int(name == "v_proj" and lift)
                nxt = directory(name, number+1)/"plan.json"
                if minimum and (source != target) != (number == 1 and name == "v_proj"):
                    raise RuntimeError("unexpected transition schedule")
                if any(sha256(path/"vk.bin") != domain["keys"][k] for k, path in keys.items()):
                    raise RuntimeError("pinned key changed")
                adapters[name], receipt = finalize_round(
                    partial(command, name), keys[labels[name]], keys[f"{source}-{target}"],
                    work/name/"base.json", directories[name], directories[name]/"private", schedule,
                    nxt, terminals[name], "gram", rank=source, minimum=minimum and target != source,
                    lifted_command=partial(invoke, target) if target != source else None)
                plans[name] = read_json(nxt)
                if receipt["raw_squared_residual"] != int(row[name.split("_")[0]+"_squared"]):
                    raise RuntimeError("numerical residual mismatch")
                extra = {"minimum": target != source} if minimum else {}
                receipts.append(dict(layer=name, input_rank=source, **extra, output_rank=target, **receipt))
            if lift:
                model, projections, bases, draws, heldout, _ = load(ranks["v_proj"]+1)
            nll = joint_nll(model, projections, adapters, heldout)
            if abs(nll-float(row["heldout_nll"])) > 1e-12:
                raise RuntimeError("numerical NLL mismatch")
            append_csv(output/"verified.csv", [dict(**r, nll=nll) for r in receipts])
            print("verified", number, nll, flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    for arg in ("root", "work", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--minimum", action="store_true")
    run(**vars(parser.parse_args()))
