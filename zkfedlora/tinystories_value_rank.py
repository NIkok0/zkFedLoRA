"""Separate value-projection truncation error from quantization and test mixed rank."""

import argparse
import math
from pathlib import Path

import numpy as np

from .aggregation_error_bench import TOLERANCE_DENOMINATOR, candidate_for
from .decoder_round_smoke import write_json
from .phase5_bench import append_csv
from .tinystories_aggregation_loop import DENOMINATOR, THRESHOLD, WEIGHTS, error_squared, weight_sum
from .tinystories_alignment_long_horizon import MODES, ROUNDS, csv_rows, late_round_stability
from .tinystories_alignment_replication import summarize
from .tinystories_federated_bench import adapter_from_json, read_json
from .tinystories_joint_projection import LAYERS, joint_inputs, simulate


RANKS = {"out_proj": 4, "v_proj": 8}
AUDIT_ROUNDS = 3
TOLERANCE = 1 / TOLERANCE_DENOMINATOR


def error_from_squared(value):
    return math.sqrt(value)/DENOMINATOR


def inspect_targets(model, projections, bases, draws, heldout, reference, output, rank):
    checked = 0
    for seed, train in draws.items():
        def diagnose(row, terminals):
            nonlocal checked
            original = reference[seed, row["round"], "aligned"]
            if (abs(row["heldout_nll"] - float(original["heldout_nll"])) > 1e-12 or
                    any(row[f"{name}_squared_residual"] != int(original[f"{name}_squared_residual"]) for name in LAYERS)):
                raise RuntimeError("the recorded value training target could not be reproduced")
            target = weight_sum(terminals["v_proj"])
            update = np.asarray(target.rows, dtype=np.float64) / DENOMINATOR
            singular = np.linalg.svd(update, compute_uv=False)
            tails = np.sqrt(np.r_[np.cumsum(singular[::-1]**2)[::-1], 0])
            actual = error_from_squared(row["v_proj_squared_residual"])
            if actual + 1e-12 < tails[rank]:
                raise RuntimeError(f"rank-{rank} Q16 output beats the floating-point lower bound")
            lifted = adapter_from_json(candidate_for(target, WEIGHTS, RANKS["v_proj"]), rank=RANKS["v_proj"])
            rank8 = error_from_squared(error_squared(target, lifted))
            name = "original_value_error.csv" if rank == 4 else "mixed_value_error.csv"
            measures = {
                "seed": seed, "round": row["round"], f"rank{rank}_q16_error": actual,
                f"rank{rank}_svd_lower_bound": float(tails[rank]),
                f"rank{rank}_q16_excess": float(actual-tails[rank]),
                f"rank{rank}_q16_within_bound": int(row["v_proj_squared_residual"]<=THRESHOLD),
                f"rank{rank}_lower_bound_within_tolerance": int(tails[rank]<=TOLERANCE),
                "rank8_balanced_q16_error": rank8,
                "min_float_rank_for_tolerance": int(np.flatnonzero(tails<=TOLERANCE)[0]),
            }
            if rank == 4:
                measures["rank8_svd_lower_bound"] = float(tails[8])
            append_csv(output / name, [measures])
            checked += 1

        simulate(model, projections, bases, seed, train, heldout, modes=("aligned",), diagnose=diagnose)
    return checked


def test_mixed(model, projections, bases, draws, heldout, reference, output):
    rows = []
    for seed, train in draws.items():
        result, _ = simulate(model, projections, bases, seed, train, heldout)
        if any(abs(r["initial_nll"]-float(reference[seed, r["round"], r["variant"]]["initial_nll"])) > 1e-12 for r in result):
            raise RuntimeError("the rank lift changed the initial checkpoint")
        append_csv(output / "per_split.csv", result)
        rows.extend(result)
        print(f"Rank8 seed {seed}: " + ", ".join(f"{r['variant']}={r['heldout_nll']:.8f}" for r in result[-len(MODES):]),
              flush=True)
    summarize(rows, output, rounds=ROUNDS, modes=MODES)
    late_round_stability(rows, output)
    eligible = [
        seed for seed in draws
        if all(r["within_original_bound"] for r in rows
               if r["seed"] == seed and r["variant"] == "aligned" and r["round"] <= AUDIT_ROUNDS)
    ]
    historical_failures = [
        seed for seed in eligible
        if any(int(reference[seed, number, "aligned"]["v_proj_squared_residual"]) > THRESHOLD
               for number in range(1, AUDIT_ROUNDS+1))
    ]
    return min(historical_failures or eligible, default=None)


def main(args):
    args.output.mkdir()
    metadata = read_json(args.baseline / "environment.json")
    reference = {(int(r["seed"]), int(r["round"]), r["variant"]): r for r in csv_rows(args.baseline / "per_split.csv")}
    ranks = None if args.diagnose == "original" else RANKS
    model, projections, bases, draws, heldout, manifest = joint_inputs(
        args.model, args.dataset, args.source, args.threads, ranks=ranks,
    )
    if (len(reference) != len(draws)*ROUNDS*len(MODES) or
            any(metadata[key] != manifest[key] for key in ("checkpoint_sha256", "dataset_sha256", "source_windows_sha256"))):
        raise RuntimeError("baseline results came from another input checkpoint or data split")
    if args.diagnose:
        rank = 4 if args.diagnose == "original" else RANKS["v_proj"]
        checked = inspect_targets(model, projections, bases, draws, heldout, reference, args.output, rank)
        if checked != len(draws)*ROUNDS:
            raise RuntimeError("missing values in the compression diagnostic")
        print(f"Reproduced and diagnosed {checked} rank-{rank} value-projection targets", flush=True)
    else:
        seed = test_mixed(model, projections, bases, draws, heldout, reference, args.output)
        write_json(args.output / "environment.json", {
            **metadata, "projection_ranks": RANKS, "initialization": "original rank-4 factors plus four value rows with zero B columns",
            "numeric_threads": args.threads, "audit_seed": seed, "audit_rounds": AUDIT_ROUNDS,
            "audit_selection": "first seed with an original value gate failure and both mixed projections in bound for all audit rounds, else first in-bound seed",
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "dataset", "source", "baseline", "output"):
        parser.add_argument(f"--{flag}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--diagnose", nargs="?", const="original", choices=("original", "mixed"))
    main(parser.parse_args())
