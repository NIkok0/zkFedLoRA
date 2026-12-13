"""Interleave four Groth16 configurations on identical dynamic-loop plans and factors."""
import csv
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from .aggregation_error_bench import gram_squared
from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .rank_lower_bound import verify_dominance
from .tinystories_aggregation_loop import CLIENTS, THRESHOLD, WEIGHTS, weight_sum, error_squared
from .tinystories_federated_bench import adapter_from_json, read_json
from .tinystories_minimum_policy import run

MODES = ("dense", "gram", "minimum", "short")


def measure(*command):
    start = perf_counter()
    p = subprocess.run(command, capture_output=True, text=True)
    elapsed = round(1000*(perf_counter()-start), 3)
    log = p.stdout+p.stderr
    if p.returncode:
        raise RuntimeError(log)
    return elapsed, log


def metric(log, stage, field="took"):
    match = re.search(rf"{stage} done .*?{field}=([\d.]+)", log)
    if not match:
        raise ValueError(log)
    return float(match[1])


def paired(root, loop, work):
    orders = [seq[i:]+seq[:i] for seq in (MODES, MODES[::-1]) for i in range(len(seq))]
    for number in range(1, 9):
        r = 4 if number == 1 else 5
        d = loop/f"v_proj/round-{number}"
        receipt, plan, candidate = d/"result.json", d/"aggregation-plan.json", d/"candidate.json"
        tool = root/"minimum" if r == 4 else loop/"5-5/tool"
        keys = dict(dense=work/f"dense{r}", gram=root/("rank-lift-keys-5" if r == 4 else "switch-agg5"),
                    short=work/f"short{r}/keys", minimum=root/"min-keys" if r == 4 else loop/"5-5/keys")
        local = root/("joint-value-keys" if r == 4 else "switch-local5")
        run(tool, "verify-decoder-round", local/"vk.bin", d/"plan.json", d/"submissions", receipt)
        raw = read_json(d/"upper.json")
        if raw["clients"] != [read_json(d/f"submissions/client-{c}/step-1/adapter.json") for c in CLIENTS]:
            raise ValueError("unexpected local outputs")
        clients = [adapter_from_json(c, rank=r) for c in raw["clients"]]
        out = adapter_from_json(raw["candidate"], rank=5)
        upper = error_squared(weight_sum(clients), out)
        lower = verify_dominance([(a.b.rows, a.a.rows) for a in clients], 4, THRESHOLD,
                                 read_json(d/"lower.json"), client_rank=r)
        if (not upper == gram_squared(clients, out, WEIGHTS) <= THRESHOLD < lower
                or raw["candidate"] != read_json(candidate)
                or int(read_json(plan)["max_squared_residual"]) != THRESHOLD):
            raise ValueError("unmatched aggregation statement")
        # Shorter circuits take an exact prefix of the very same integer directions.
        w = read_json(d/"lower.json")
        n = next(j for j in range(1, len(w["bounds"])+1) if sum(w["bounds"][:j]) > THRESHOLD)
        if n != 6-r:
            raise ValueError("unavailable short profile")
        short = dict(columns=[row[:4+n] for row in w["columns"]], bounds=w["bounds"][:n])
        short_lower = verify_dominance([(a.b.rows, a.a.rows) for a in clients], 4, THRESHOLD,
                                       short, client_rank=r)
        lower_path = work/f"short-r{number}.json"
        write_json(lower_path, short)
        # Rotate order to distribute warm-cache effects. Each CLI loads its own key.
        for position, mode in enumerate(orders[(number-1) % len(orders)], 1):
            key = keys[mode]
            proof = work/f"r{number}-{mode}.bin"
            joint = mode in ("minimum", "short")
            binary = work/f"short{r}/tool" if mode == "short" else tool
            args = ["prove-minimum-rank" if joint else "prove-aggregation-error",
                    key, plan, d/"upper.json"]
            if joint:
                args.append(lower_path if mode == "short" else d/"lower.json")
            ms, log = measure(binary, *args, proof)
            verify_ms, verify_log = measure(tool, "verify-aggregation-error", key/"vk.bin",
                                             receipt, plan, candidate, proof)
            if "ACCEPT AGGREGATION ERROR" not in verify_log:
                raise ValueError(verify_log)
            if not joint:
                run(tool, "verify-aggregation-error", keys["minimum"]/"vk.bin", receipt, plan,
                    candidate, proof, reject="invalid aggregation error proof")
            yield dict(round=number, input_rank=r, output_rank=5, position=position, mode=mode,
                       plan_hash=sha256(plan), upper=upper, threshold=THRESHOLD,
                       terms=(n if mode == "short" else 3) if joint else 0,
                       lower=(short_lower if mode == "short" else lower) if joint else "",
                       constraints=int(metric(log, "prover", "nbConstraints")),
                       pk_bytes=(key/"pk.bin").stat().st_size, vk_sha256=sha256(key/"vk.bin"),
                       prove_cli_ms=ms, solve_ms=metric(log, "solver"), groth16_ms=metric(log, "prover"),
                       verify_cli_ms=verify_ms, verify_core_ms=metric(verify_log, "verifier"),
                       proof_bytes=proof.stat().st_size, verified=1, rejected_by_minimum=int(not joint))


if __name__ == "__main__":
    root, loop, work = [Path(x).resolve() for x in sys.argv[1:]]
    with (work/"paired.csv").open("x") as f:
        for row in paired(root, loop, work):
            if not f.tell():
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row["round"], row["mode"], row["constraints"], row["prove_cli_ms"], flush=True)
