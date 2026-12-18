"""Test witness capacity on archived rank-eight targets without changing training."""
import sys
from pathlib import Path

from .phase5_bench import append_csv
from .rank_lower_bound import propose_dominance, verify_dominance
from .tinystories_adaptive import ROOT
from .tinystories_aggregation_loop import THRESHOLD, weight_sum
from .tinystories_alignment_long_horizon import csv_rows
from .tinystories_alignment_replication import aggregate
from .tinystories_joint_projection import LAYERS, joint_inputs, joint_initial, joint_terminals
from .tinystories_rank_lift import lift_value_target
from .tinystories_value_rank import RANKS


def run(model_dir, output):
    model, projections, bases, draws, _, _ = joint_inputs(
        model_dir, model_dir/"TinyStoriesV2-GPT4-valid.txt", ROOT/"results/tinystories_alignment_long_horizon", 2, ranks=RANKS)
    cases = {(int(r["seed"]), int(r["round"])): r for r in
             csv_rows(ROOT/"results/tinystories_rank_lift/fixed_targets.csv")
             if r["client_rank"] == "8" and int(r["original_value_squared"]) > THRESHOLD}
    rows = []
    for seed in sorted({k[0] for k in cases}):
        adapters = joint_initial(seed, projections)
        for number in range(1, 1+max(n for s, n in cases if s == seed)):
            terminals = joint_terminals(model, projections, bases, adapters, draws[seed], number)
            choices = {n: aggregate("aligned", terminals[n]) for n in LAYERS}
            adapters = {n: choices[n][0] for n in LAYERS}
            if (seed, number) not in cases:
                continue
            ref = cases[seed, number]
            clients = terminals["v_proj"]
            _, lifted = lift_value_target(clients, 8)
            if choices["v_proj"][1] != int(ref["original_value_squared"]) or lifted != int(ref["lifted_value_squared"]):
                raise RuntimeError("target mismatch")
            factors = [(c.b.rows, c.a.rows) for c in clients]
            lower, shift = propose_dominance(weight_sum(clients).rows, factors, 8, THRESHOLD)
            bound = verify_dominance(factors, 8, THRESHOLD, lower)
            fits = all(-(1<<26) <= x < (1<<26) for row in lower["columns"] for x in row)
            fits &= all(0 <= b < (1<<64) for b in lower["bounds"])
            terms = len(lower["bounds"])
            rows.append(dict(seed=seed, round=number, terms=terms, shift=shift, lower=bound,
                             threshold=THRESHOLD, upper=lifted, fits_one=int(fits and terms==1),
                             fits_three=int(fits and terms<=3)))
    if len(rows) != 6:
        raise RuntimeError("missing historical cases")
    append_csv(output/"rank8_coverage.csv", rows)


if __name__ == "__main__":
    run(*(Path(s).resolve() for s in sys.argv[1:]))
