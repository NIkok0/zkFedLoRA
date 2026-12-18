"""Numerical continuation of the rank transition through round eight."""
import math
import sys
from pathlib import Path

from .phase5_bench import append_csv
from .tinystories_aggregation_loop import DENOMINATOR, THRESHOLD
from .tinystories_alignment_replication import aggregate
from .tinystories_federated_bench import adapter_from_json, read_json
from .tinystories_joint_projection import LAYERS, joint_inputs, joint_nll, joint_terminals


def run(model_dir, work, output):
    seed = 20261211
    source = Path(__file__).resolve().parents[1] / "experiments/results/tinystories_alignment_long_horizon"
    ranks = dict(out_proj=4, v_proj=5)
    model, projections, bases, draws, heldout, _ = joint_inputs(
        model_dir, model_dir / "TinyStoriesV2-GPT4-valid.txt", source, 2, ranks=ranks)
    adapters = {n: adapter_from_json(read_json(work / n / "round-3/candidate.json"), rank=ranks[n])
                for n in LAYERS}
    feasible = True
    rows = []
    for number in range(4, 9):
        terminals = joint_terminals(model, projections, bases, adapters, draws[seed], number)
        results = {n: aggregate("aligned", terminals[n]) for n in LAYERS}
        adapters = {n: results[n][0] for n in LAYERS}
        errors = {n: results[n][1] for n in LAYERS}
        within = max(errors.values()) <= THRESHOLD
        feasible &= within
        rows.append(dict(seed=seed, round=number, **errors,
                         **{n+"_error": math.sqrt(v)/DENOMINATOR for n, v in errors.items()},
                         within=int(within), feasible_prefix=int(feasible),
                         heldout_nll=joint_nll(model, projections, adapters, heldout)))
    append_csv(output, rows)


if __name__ == "__main__":
    run(*(Path(p).resolve() for p in sys.argv[1:]))
