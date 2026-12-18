"""Replay all observed 4->5 lift events on both trajectories. Export no subspaces."""
import math
import sys
from pathlib import Path

from .phase5_bench import append_csv
from .rank_lower_bound import propose_bound, verify_bound, propose_dominance, verify_dominance
from .tinystories_adaptive import ROOT
from .tinystories_aggregation_loop import THRESHOLD, DENOMINATOR, weight_sum
from .tinystories_alignment_long_horizon import csv_rows
from .tinystories_alignment_replication import aggregate
from .tinystories_joint_projection import LAYERS, joint_inputs, joint_initial, joint_terminals
from .tinystories_rank_lift import lift_value_target


def run(model_dir, output):
    model, projections, bases, draws, _, _ = joint_inputs(
        model_dir, model_dir/"TinyStoriesV2-GPT4-valid.txt", ROOT/"results/tinystories_alignment_long_horizon", 2)
    for variant, mode in (("adaptive_svd", "balanced"), ("adaptive", "aligned")):
        seen = set()
        for row in csv_rows(ROOT/"results/tinystories_adaptive"/f"{variant}.csv"):
            if row["v_input"] == row["v_output"]:
                continue
            seed, number = int(row["seed"]), int(row["round"])
            if seed in seen or (row["v_input"], row["v_output"]) != ("4", "5"):
                raise ValueError("expected a single rank-four lift per affected trajectory")
            seen.add(seed)
            adapters = joint_initial(seed)
            for step in range(1, number+1):
                clients = joint_terminals(model, projections, bases, adapters, draws[seed], step)
                choices = {n: aggregate(mode, clients[n]) for n in LAYERS}
                adapters = {n: choices[n][0] for n in LAYERS}
            target = weight_sum(clients["v_proj"]).rows
            _, lifted = lift_value_target(clients["v_proj"], 4)
            if (choices["v_proj"][1] != int(row["pre_lift_squared"]) or
                    lifted != int(row["v_squared"]) or lifted > THRESHOLD):
                raise RuntimeError("lift event not reproduced")
            witness = propose_bound(target, 4, THRESHOLD)
            lower = verify_bound(target, 4, THRESHOLD, witness)
            factors = [(c.b.rows, c.a.rows) for c in clients["v_proj"]]
            small, shift = propose_dominance(target, factors, 4, THRESHOLD)
            direct = verify_dominance(factors, 4, THRESHOLD, small)
            append_csv(output, [dict(variant=variant, seed=seed, round=number, terms=len(witness["bounds"]),
                                     lower_squared=lower, threshold=THRESHOLD, lifted_squared=lifted,
                                     lower_error=math.sqrt(lower)/DENOMINATOR,
                                     lifted_error=math.sqrt(lifted)/DENOMINATOR,
                                     dominance_lower_squared=direct, shift=shift, columns=4+len(small["bounds"]))])


if __name__ == "__main__":
    run(*(Path(p).resolve() for p in sys.argv[1:]))
