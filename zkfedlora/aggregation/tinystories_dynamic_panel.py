"""Paired training panel. Budgets in thousandths apply to v_proj only."""
import csv
import sys
from pathlib import Path

from .arithmetic import Matrix
from .layer import Adapter
from .rank_lower_bound import select_certificate
from .tinystories_aggregation_loop import DENOMINATOR, THRESHOLD, weight_sum
from .tinystories_alignment_replication import INITIAL_SEEDS
from .tinystories_dynamic_loop import ROOT, choose, digest
from .tinystories_joint_projection import joint_initial, joint_inputs, joint_nll, joint_terminals

SCHEDULES = {"tight": (1,)*8, "standard": (2,)*8, "loose": (4,)*8,
             "staged": (1, 1, 4, 4, 1, 1, 4, 4)}
FIXED = {"fixed4": (4, 4), "fixed5": (5, 5), "fixed8": (8, 8), "force5": (4, 5)}


def threshold(unit):
    return (unit*DENOMINATOR)**2 // 1000000


def initial(seed, rank):
    if rank == 4:
        return joint_initial(seed)
    # Use exactly the old rank-8 initializer, retaining its first extra A row for rank 5.
    from .tinystories_alignment_replication import initial_adapter
    result = joint_initial(seed)
    v = result["v_proj"]
    extra = initial_adapter(seed+1000003+2000003)
    result["v_proj"] = Adapter(Matrix(v.a.rows + extra.a.rows[:rank-4]),
                               Matrix(tuple(row+(0,)*(rank-4) for row in v.b.rows)))
    return result


def resize(projection, rank):
    import torch
    if projection.a.shape[0] != rank:
        for name, shape in (("a", (rank, 64)), ("b", (64, rank))):
            setattr(projection, name, torch.nn.Parameter(torch.zeros(shape, dtype=torch.float64)))


def panel(root, folder, offset, workers):
    path = root/"tiny-stories-1m"
    model, projections, bases, draws, heldout, _ = joint_inputs(
        path, path/"TinyStoriesV2-GPT4-valid.txt", ROOT/"results/tinystories_alignment_long_horizon", 1)
    for seed in INITIAL_SEEDS[offset::workers]:
        cache, losses = {}, {}
        with (folder/f"{seed}.csv").open("x") as f:
            for mode in (*FIXED, *SCHEDULES):
                r, forced = FIXED.get(mode, (4, None))
                adapters = initial(seed, r)
                for i, unit in enumerate(SCHEDULES.get(mode, SCHEDULES["standard"]), 1):
                    start = digest(adapters)
                    key = (i, start)
                    if key not in cache:
                        resize(projections["v_proj"], r)
                        terms = joint_terminals(model, projections, bases, adapters, draws[seed], i)
                        cache[key] = (terms["v_proj"], choose(terms["out_proj"], [4]), {})
                    clients, (out, out_err), candidates = cache[key]
                    limit = threshold(unit)
                    for k in ([forced] if forced else range(2, 17)):
                        if k not in candidates:
                            candidates[k] = choose(clients, [k])
                        value, err = candidates[k]
                        if forced or err <= limit:
                            break
                    else:
                        raise RuntimeError("rank search exhausted")
                    w = None
                    if not forced:
                        w = select_certificate(weight_sum(clients).rows,
                            [(c.b.rows, c.a.rows) for c in clients], k, limit, r, (3, 6, 9, 10))
                    adapters = dict(out_proj=out, v_proj=value)
                    end = digest(adapters)
                    loss = ""
                    if i == 8:
                        if end not in losses:
                            resize(projections["v_proj"], k)
                            losses[end] = joint_nll(model, projections, adapters, heldout)
                        loss = losses[end]
                    row = dict(seed=seed, mode=mode, round=i, input_rank=r, output_rank=k,
                               v_sse=err, out_sse=out_err, threshold=limit, out_threshold=THRESHOLD,
                               terms=len(w["bounds"]) if w else 0, lower=sum(w["bounds"]) if w else 0,
                               adapter_bytes=2048*(8+r+k), final_nll=loss, start=start, end=end)
                    if not f.tell():
                        writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    r = k
                print(seed, mode, loss, flush=True)


if __name__ == "__main__":
    panel(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
