"""Test one-rank server-side lifts on unchanged TinyStories client updates."""

import argparse
import math
from pathlib import Path

from .aggregation_error_bench import candidate_for, gram_squared
from .phase5_bench import append_csv
from .tinystories_aggregation_loop import DENOMINATOR, THRESHOLD, WEIGHTS, error_squared, weight_sum
from .tinystories_alignment_long_horizon import csv_rows
from .tinystories_federated_bench import adapter_from_json
from .tinystories_joint_projection import LAYERS, joint_inputs, simulate
from .tinystories_value_rank import RANKS


def lift_value_target(terminals, client_rank):
    target = weight_sum(terminals)
    rank = client_rank + 1
    candidate = adapter_from_json(candidate_for(target, WEIGHTS, rank), rank=rank)
    squared = error_squared(target, candidate)
    if squared != gram_squared(terminals, candidate, WEIGHTS):
        raise RuntimeError("dense and Gram residual calculations disagree")
    return candidate, squared


def run(args):
    args.output.mkdir()
    ranks = RANKS if args.client_rank == RANKS["v_proj"] else dict.fromkeys(LAYERS, args.client_rank)
    model, projections, bases, draws, heldout, _ = joint_inputs(
        args.model, args.dataset, args.source, args.threads, ranks=ranks,
    )
    reference = {(int(r["seed"]), int(r["round"])): r for r in csv_rows(args.baseline / "per_split.csv")
                 if r["variant"] == "aligned"}
    targets = []
    for seed, train in draws.items():
        def inspect(row, terminals):
            original = reference[seed, row["round"]]
            if (abs(float(original["heldout_nll"])-row["heldout_nll"]) > 1e-12 or
                    any(int(original[f"{name}_squared_residual"]) != row[f"{name}_squared_residual"] for name in LAYERS)):
                raise RuntimeError("the original aligned local updates did not reproduce")
            _, lifted = lift_value_target(terminals["v_proj"], args.client_rank)
            value, out = (row[f"{name}_squared_residual"] for name in ("v_proj", "out_proj"))
            targets.append(dict(
                seed=seed, round=row["round"], client_rank=args.client_rank, output_rank=args.client_rank+1,
                original_value_squared=value, lifted_value_squared=lifted, unchanged_out_squared=out,
                original_value_error=math.sqrt(value)/DENOMINATOR, lifted_value_error=math.sqrt(lifted)/DENOMINATOR,
                old_joint_within_bound=int(max(out, value)<=THRESHOLD),
                lifted_joint_within_bound=int(max(out, lifted)<=THRESHOLD),
            ))

        simulate(model, projections, bases, seed, train, heldout, modes=("aligned",), diagnose=inspect)
    if len(targets) != len(reference):
        raise RuntimeError("missing fixed-target experiments")
    append_csv(args.output / "fixed_targets.csv", targets)
    blocked = [row for row in targets if not row["old_joint_within_bound"]]
    append_csv(args.output / "summary.csv", [dict(
        client_rank=args.client_rank, output_rank=args.client_rank+1, draws=len(draws), cases=len(targets),
        original_pass=len(targets)-len(blocked), lifted_pass=sum(r["lifted_joint_within_bound"] for r in targets),
        previously_blocked_repaired=sum(r["lifted_joint_within_bound"] for r in blocked),
        max_lifted_error=max(r["lifted_value_error"] for r in targets),
    )])
    print(f"Rank {args.client_rank} to {args.client_rank+1}: "
          f"{sum(r['lifted_joint_within_bound'] for r in blocked)}/{len(blocked)} blocked targets repaired", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "dataset", "source", "baseline", "output"):
        parser.add_argument(f"--{flag}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--client-rank", type=int, choices=(4, 8), required=True)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())
