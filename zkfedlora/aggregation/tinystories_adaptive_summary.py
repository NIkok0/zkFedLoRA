"""Summarize paired training and model payloads. Fixed runs keep training past violations."""
import sys
from pathlib import Path
from statistics import mean, median

import numpy as np

from .phase5_bench import append_csv
from .tinystories_adaptive import BASE, ROOT, THRESHOLD, csv_rows


def run(output):
    cost = csv_rows(output / "cost.csv")
    bundles, statements, cpu = {}, {}, {}
    for rank in (4, 5, 8):
        samples = [r for r in cost if int(r["rank"]) == rank and r["verified"] == "1"]
        if len(samples) != 4:
            raise ValueError("expected four verified timings")
        bundles[rank], = {int(r["proof_bytes"]) for r in samples}
        statements[rank], = {int(r["statement_bytes"]) for r in samples}
        cpu[rank] = median(float(r["cpu_s"]) for r in samples)

    adaptive = csv_rows(output / "adaptive.csv")
    keys = {(int(r["seed"]), int(r["round"])) for r in adaptive}
    seeds = sorted({k[0] for k in keys})
    if len(seeds) != 12 or len(keys) != 96 or len(adaptive) != 96:
        raise ValueError("missing adaptive draws")
    groups = {}
    for label, mode, rank in (("factor4", "factor", 4), ("svd4", "balanced", 4),
                              ("aligned4", "aligned", 4), ("aligned8", "aligned", 8), ("svd8", "balanced", 8)):
        folder = BASE if rank == 4 else ROOT / "results/tinystories_value_rank"
        groups[label] = [dict(seed=r["seed"], round=r["round"], heldout_nll=r["heldout_nll"],
                              v_input=rank, v_output=rank, within=r["within_original_bound"])
                         for r in csv_rows(folder / "per_split.csv") if r["variant"] == mode]
    groups["adaptive"] = adaptive
    groups["adaptive_svd"] = csv_rows(output / "adaptive_svd.csv")
    summary, paired = [], []
    for label, rows in groups.items():
        by_key = {(int(r["seed"]), int(r["round"])): r for r in rows}
        if len(rows) != 96 or set(by_key) != keys:
            raise ValueError("unpaired runs")
        for seed in seeds:
            draw = [by_key[seed, n] for n in range(1, 9)]
            incoming = [int(r["v_input"]) for r in draw]
            outgoing = [int(r["v_output"]) for r in draw]
            if incoming[1:] != outgoing[:-1]:
                raise ValueError("rank discontinuity")
            if label.startswith("adaptive"):
                if incoming[0] != 4:
                    raise ValueError("wrong starting rank")
                for r in draw:
                    rank = int(r["v_input"])
                    expected = rank + int(rank < 8 and int(r["pre_lift_squared"]) > THRESHOLD)
                    if int(r["v_output"]) != expected:
                        raise ValueError("incorrect lift")
                    if int(r["within"]) != int(max(int(r["v_squared"]), int(r["out_squared"])) <= THRESHOLD):
                        raise ValueError("incorrect gate")
            # Four clients, two step submissions, both projections. Charge each
            # Q16 adapter as signed int32 entries, four unicast downloads,
            # plus two single published certificates. Exclude JSON and keys.
            upload = sum(8*128*4*(4+r) for r in incoming)
            download = sum(4*128*4*(4+r) for r in outgoing)
            proofs = sum(8*(bundles[4]+bundles[r])+2*164 for r in incoming)
            public = sum(8*(statements[4]+statements[r]) for r in incoming)
            paired.append(dict(strategy=label, seed=seed, passed=sum(int(r["within"]) for r in draw),
                               final_nll=float(draw[-1]["heldout_nll"]), mean_input=mean(incoming),
                               mean_output=mean(outgoing), lifts=outgoing[-1]-incoming[0],
                               adapter_bytes=upload+download, proof_bytes=proofs, statement_bytes=public,
                               modeled_bytes=upload+download+proofs+public,
                               estimated_local_cpu_s=sum(8*(cpu[4]+cpu[r]) for r in incoming)))
        subset = paired[-12:]
        summary.append(dict(strategy=label, passed=sum(r["passed"] for r in subset),
                            complete=sum(r["passed"]==8 for r in subset), lifts=sum(r["lifts"] for r in subset),
                            **{k: mean(r[k] for r in subset) for k in ("final_nll", "mean_input", "mean_output",
                               "adapter_bytes", "proof_bytes", "statement_bytes", "modeled_bytes", "estimated_local_cpu_s")}))
    rng = np.random.default_rng(20261211)
    indices = rng.integers(0, 12, size=(20000, 12))
    def final(label):
        return np.array([r["final_nll"] for r in paired if r["strategy"] == label])
    for row in summary:
        for strategy in ("adaptive", "adaptive_svd"):
            delta = final(strategy) - final(row["strategy"])
            lo, hi = np.quantile(delta[indices].mean(axis=1), [.025, .975])
            row[strategy+"_minus_baseline"] = delta.mean()
            row[strategy+"_paired_lo"] = lo
            row[strategy+"_paired_hi"] = hi
    append_csv(output / "per_seed.csv", paired)
    append_csv(output / "summary.csv", summary)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
