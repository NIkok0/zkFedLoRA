"""Train and prove the next value projection after a verified 5 -> 4 branch."""
import os
import sys
from pathlib import Path

from .decoder_round_smoke import write_json
from .phase5_bench import append_csv
from .rank_lower_bound import select_certificate
from .resident_prover import resident_decoder_prover
from .statement import StepContext
from .tinystories_aggregation_loop import CLIENTS, WEIGHTS, weight_sum
from .tinystories_dynamic_loop import ROOT, SEED, choose, encoded, read_json
from .tinystories_dynamic_panel import threshold
from .tinystories_federated_bench import adapter_from_json
from .tinystories_joint_projection import joint_inputs, joint_terminals
from .tinystories_joint_projection_audit import run_proofs
from .tinystories_minimum_policy import run
from .tinystories_projection_bench import projection_witness


def consume(root, folder):
    prefix = folder/"reduction"
    d = folder/"consumer"
    d.mkdir()
    plan = read_json(prefix/"next.json")
    write_json(d/"plan.json", plan)
    model_dir = root/"tiny-stories-1m"
    model, projections, bases, draws, heldout, _ = joint_inputs(
        model_dir, model_dir/"TinyStoriesV2-GPT4-valid.txt", ROOT/"results/tinystories_alignment_long_horizon", 2)
    adapters = {n: adapter_from_json(read_json(p)) for n, p in
                [("v_proj", prefix/"candidate.json"), ("out_proj", root/"mandatory/out_proj/round-2/candidate.json")]}
    tool = root/"switch4"
    keys = root/"joint-value-keys"
    tasks = []

    def observe(name, client, step, loss, start, x, g, result):
        if name != "v_proj":
            return
        rel = Path(f"client-{client}/step-{step}")
        public, private = d/"submissions"/rel, d/"private"/rel
        public.mkdir(parents=True)
        private.mkdir(parents=True)
        context, witness = private/"context.bin", private/"witness.json"
        context.write_bytes(StepContext(bytes.fromhex(plan["run_id"]), 3, client, step,
                                        bytes.fromhex(plan["parent_state"])).encode())
        write_json(witness, projection_witness(bases[name], start, x, g, result))
        write_json(public/"adapter.json", encoded(result.updated))
        run(tool, "projection-statement", context, witness, public/"statement.bin")
        tasks.append((public/"statement.bin", witness, public/"decoder.bin",
                      dict(layer=name, round=3, client=client, step=step)))

    clients = joint_terminals(model, projections, bases, adapters, draws[SEED], 3, observe)["v_proj"]
    candidate, upper = choose(clients, [4])
    w = select_certificate(weight_sum(clients).rows, [(c.b.rows, c.a.rows) for c in clients],
                           4, threshold(4), 4, (1,))
    if not w or upper > threshold(4):
        raise ValueError("rank 4 cannot be certified")
    with resident_decoder_prover(tool, keys, env=dict(os.environ), projection=True) as worker:
        run_proofs({"v_proj": [worker]}, tasks, folder)
    run(tool, "aggregate-decoder-round", keys/"vk.bin", d/"plan.json", d/"submissions", d/"result.json")
    receipt = read_json(d/"result.json")
    if [c["client_id"] for c in receipt["accepted"]] != list(CLIENTS) or receipt["rejected"]:
        raise ValueError("invalid clients")
    keep, joint = root/"keep-study/keep4", root/"keep-study/keep4-keys"
    write_json(d/"candidate.json", encoded(candidate))
    write_json(d/"witness.json", dict(clients=[encoded(c) for c in clients], candidate=encoded(candidate)))
    write_json(d/"lower.json", w)
    run(keep, "plan-aggregation-error", d/"result.json", d/"candidate.json", *map(str, WEIGHTS),
        str(threshold(4)), d/"aggregation-plan.json")
    proof = d/"aggregation-proof.bin"
    elapsed = run(keep, "prove-minimum-rank", joint, d/"aggregation-plan.json", d/"witness.json", d/"lower.json", proof)
    write_json(d/"schedule.json", dict(read_json(prefix/"schedule-3.json"), round=4))
    verify = run(keep, "plan-next-aggregation-round", keys/"vk.bin", joint/"vk.bin", d/"plan.json",
                 d, d/"schedule.json", str(threshold(4)), d/"next.json")
    append_csv(folder/"consumer.csv", [dict(seed=SEED, round=3, input_rank=4, output_rank=4,
        initial=plan["initial_adapter"], upper=upper, threshold=threshold(4), lower=sum(w["bounds"]),
        prove_ms=elapsed, verify_advance_ms=verify, proof_bytes=proof.stat().st_size,
        successor=read_json(d/"next.json")["initial_adapter"])])


if __name__ == "__main__":
    consume(*[Path(a).resolve() for a in sys.argv[1:]])
