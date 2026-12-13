"""Paired BN254 aggregation proofs over synthetic, nonzero Q16 matrices."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from .aggregation_error_bench import candidate_for, gram_squared
from .decoder_rank_bench import verify_failure
from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .decoder_smoke import matrix
from .layer import Adapter
from .phase5_bench import profiled_child, reported_rss
from .rank_lower_bound import prefix_bounds, verify_dominance
from .tinystories_aggregation_loop import weight_sum
from .tinystories_paired_cost import metric

MODES = ("dense", "low-rank", "minimum")
CASES = ((64, 8, 4), (128, 4, 4), (256, 4, 4), (64, 8, 8))


def prepare(work, width, count, rank):
    label = str(width) if rank == 4 else f"{width}r{rank}"
    case = work/f"case-{label}"
    case.mkdir()
    tool = work/f"tool{width}-{rank}"
    rng = np.random.default_rng(20261211)
    base = case/"base.json"
    write_json(base, [0]*(width*width))
    shared = {name: rng.integers(-4096, 4097, size=shape)
              for name, shape in (("a", (rank, width)), ("b", (width, rank)))}
    raw, accepted = [], []
    for i in range(1, count+1):
        update = {name: (m+rng.integers(-96, 97, size=m.shape)).ravel().tolist() for name, m in shared.items()}
        path = case/f"client-{i}.json"
        write_json(path, update)
        info, _, _ = profiled_child([str(tool), "projection-round-bindings", str(base), str(path)], os.environ)
        accepted.append(dict(client_id=i, adapter_digest=json.loads(info)["initial_adapter"]))
        raw.append(update)
    state = hashlib.sha256(f"synthetic-q16-panel/{width}/{count}".encode()).hexdigest()
    write_json(case/"receipt.json", dict(state_digest=state, accepted=accepted))

    def adapter(data):
        return Adapter(matrix(data["a"], width), matrix(data["b"], rank))

    clients = list(map(adapter, raw))
    m = weight_sum(clients)
    weights = (1,)*count
    candidate = candidate_for(m, weights, rank)
    out = adapter(candidate)
    diff = m.add(out.b.matmul(out.a).map(lambda x: -count*x))
    upper = sum(x*x for row in diff.rows for x in row)
    threshold = (count * 2**32)**2 // 500**2
    w = prefix_bounds(m.rows, rank, 3, 25, balance=True)
    lower = verify_dominance([(c.b.rows, c.a.rows) for c in clients], rank-1, threshold, w, client_rank=rank)
    if not 0 < upper == gram_squared(clients, out, weights) <= threshold < lower:
        raise ValueError("invalid common interval")
    write_json(case/"lower.json", w)
    write_json(case/"upper.json", dict(clients=raw, candidate=candidate))
    write_json(case/"candidate.json", candidate)
    for label, limit in (("plan", threshold), ("below", upper-1)):
        profiled_child(list(map(str, [tool, "plan-aggregation-error", case/"receipt.json", case/"candidate.json",
                                      *weights, limit, case/f"{label}.json"])), os.environ)
    return dict(width=width, rank=rank, clients=count, upper=upper, threshold=threshold, lower=lower,
                plan_sha256=sha256(case/"plan.json"), inputs_sha256=sha256(case/"upper.json"))


def measure(work, record):
    width = int(record["width"])
    rank = int(record["rank"])
    tool = work/f"tool{width}-{rank}"
    label = str(width) if rank == 4 else f"{width}r{rank}"
    case = work/f"case-{label}"
    env = dict(os.environ, GOMAXPROCS="8", ZKFED_PROFILE_RSS="1")
    for trial in range(3):
        for order, mode in enumerate(MODES[trial:]+MODES[:trial], 1):
            joint = mode == "minimum"
            key = work/f"keys-{label}-{mode}"
            proof = case/f"{mode}-{trial}.bin"
            cmd = [tool, "prove-minimum-rank" if joint else "prove-aggregation-error", key,
                   case/"plan.json", case/"upper.json"]
            if joint:
                cmd.append(case/"lower.json")
            if sha256(cmd[3]) != record["plan_sha256"] or sha256(cmd[4]) != record["inputs_sha256"]:
                raise ValueError("changed inputs")
            log, prove, rss = profiled_child(list(map(str, [*cmd, proof])), env)
            args = [tool, "verify-aggregation-error", key/"vk.bin", case/"receipt.json",
                    case/"plan.json", case/"candidate.json", proof]
            result, verify, verify_rss = profiled_child(list(map(str, args)), env)
            if "ACCEPT AGGREGATION ERROR" not in result:
                raise ValueError(result)
            if trial == 0:
                args[4] = case/"below.json"
                verify_failure(list(map(str, args)), env, "invalid aggregation error proof")
            yield dict(width=width, rank=rank, clients=record["clients"], mode=mode, trial=trial+1,
                       position=order, constraints=int(metric(log, "prover", "nbConstraints")),
                       prove_ms=round(prove, 3), core_ms=metric(log, "prover"), peak_kib=reported_rss(rss),
                       verify_ms=round(verify, 3), verify_peak_kib=reported_rss(verify_rss),
                       proof_bytes=proof.stat().st_size, verified=1, threshold_swap_rejected=int(trial == 0))


def save(path, rows):
    with path.open("x") as f:
        for row in rows:
            if not f.tell():
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(*row.values(), flush=True)


if __name__ == "__main__":
    work = Path(sys.argv[1]).resolve()
    if sys.argv[2] == "prepare":
        save(work/"fixtures.csv", (prepare(work, *shape) for shape in CASES))
    elif sys.argv[2] == "prove":
        with (work/"fixtures.csv").open() as f:
            save(work/"trials.csv", (r for record in csv.DictReader(f) for r in measure(work, record)))
    else:
        raise ValueError("expected prepare or prove")
