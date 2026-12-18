"""Paired one-step rank increases on the original eight-round data schedules."""
import math
import sys
from pathlib import Path

from .phase5_bench import append_csv
from .tinystories_aggregation_loop import THRESHOLD, DENOMINATOR
from .tinystories_alignment_long_horizon import csv_rows
from .tinystories_alignment_replication import aggregate
from .tinystories_joint_projection import LAYERS, joint_inputs, joint_initial, joint_nll, joint_terminals
from .tinystories_rank_lift import lift_value_target

ROOT = Path(__file__).resolve().parents[2] / "experiments"
BASE = ROOT / "results/tinystories_joint_projection"


def run(model_dir, output, mode="aligned"):
    output.mkdir()
    cache = {}

    def load(rank):
        if rank not in cache:
            cache[rank] = joint_inputs(model_dir, model_dir / "TinyStoriesV2-GPT4-valid.txt",
                                       ROOT / "results/tinystories_alignment_long_horizon", 2,
                                       ranks=dict(out_proj=4, v_proj=rank))
        return cache[rank]

    reference = {(int(r["seed"]), int(r["round"])): r for r in csv_rows(BASE / "per_split.csv")
                 if r["variant"] == mode}
    for seed, train in load(4)[3].items():
        adapters = joint_initial(seed)
        rank = 4
        feasible = True
        rows = []
        for number in range(1, 9):
            model, projections, bases, _, heldout, _ = load(rank)
            terminals = joint_terminals(model, projections, bases, adapters, train, number)
            choices = {n: aggregate(mode, terminals[n])[:2] for n in LAYERS}
            before = choices["v_proj"][1]
            if rank == 4:
                ref = reference[seed, number]
                if any(choices[n][1] != int(ref[n+"_squared_residual"]) for n in LAYERS):
                    raise RuntimeError("diverged before first lift")
            lift = before > THRESHOLD and rank < 8
            if lift:
                choices["v_proj"] = lift_value_target(terminals["v_proj"], rank)
            successor = rank + int(lift)
            adapters = {n: choices[n][0] for n in LAYERS}
            model, projections = load(successor)[:2]
            nll = joint_nll(model, projections, adapters, heldout)
            maximum = max(c[1] for c in choices.values())
            feasible &= maximum <= THRESHOLD
            rows.append(dict(seed=seed, round=number, v_input=rank, v_output=successor, pre_lift_squared=before,
                             v_squared=choices["v_proj"][1], out_squared=choices["out_proj"][1],
                             max_error=math.sqrt(maximum)/DENOMINATOR, within=int(maximum<=THRESHOLD),
                             feasible_prefix=int(feasible), heldout_nll=nll))
            rank = successor
        append_csv(output / "adaptive.csv", rows)
        print(seed, rank, feasible, nll, flush=True)


if __name__ == "__main__":
    mode = sys.argv[3] if len(sys.argv) == 4 else "aligned"
    if mode not in ("aligned", "balanced"):
        raise ValueError("unknown strategy")
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), mode)
