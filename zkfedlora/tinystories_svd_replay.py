"""Recheck a trusted Adaptive SVD domain against a public eight-round transcript."""
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .decoder_rank_bench import verify_failure
from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .phase5_bench import append_csv
from .rank_lower_bound import propose_bound, verify_bound, propose_dominance, verify_dominance
from .tinystories_aggregation_loop import CLIENTS, STEPS, THRESHOLD, weight_sum
from .tinystories_alignment_long_horizon import csv_rows
from .tinystories_alignment_replication import aggregate
from .tinystories_federated_bench import adapter_from_json, encoded, read_json
from .tinystories_joint_projection import LAYERS
from .tinystories_joint_projection_audit import canonical_hash, genesis_for
from .tinystories_rank_lift import lift_value_target
from .tinystories_svd_chain import SEED, TRACE, policy, require_minimum_domain


def replay(root, work, output, *, minimum=False):
    domain = read_json(output/"domain.json")
    shared = canonical_hash(domain)
    if minimum:
        require_minimum_domain(domain)
    elif domain["version"] != "adaptive-svd/v1":
        raise ValueError("explicit --minimum required for minimum-rank domain")
    keys = policy(root, minimum)
    options = dict(clients=[dict(client_id=c, dataset_root="", slot=0) for c in CLIENTS],
                   min_accepted=len(CLIENTS), local_steps=STEPS)
    if (domain["keys"] != {k: sha256(p/"vk.bin") for k, p in keys.items()}
            or domain["trace"] != sha256(TRACE) or domain["options"] != options
            or domain["seed"] != SEED or domain["rounds"] != 8 or domain["threshold"] != THRESHOLD):
        raise RuntimeError("policy mismatch")
    expected = {n: genesis_for(n, shared, domain["bindings"][n], options) for n in LAYERS}
    rows = [r for r in csv_rows(TRACE) if int(r["seed"]) == SEED]
    env = dict(os.environ, GOMAXPROCS="4", ZKFED_ROUND_VERIFY_WORKERS="2", ZKFED_ROUND_REUSE_PARAMETERS="1")
    records, negatives = [], []
    with TemporaryDirectory() as tmp:
        schedule = Path(tmp)/"schedule.json"
        bad = Path(tmp)/"unexpected.json"

        def reject(case, args, diagnostic):
            verify_failure(list(map(str, args)), env, diagnostic)
            if bad.exists():
                raise RuntimeError("rejected transition produced a plan")
            negatives.append(dict(case=case, rejected=1, diagnostic=diagnostic))

        for number, row in enumerate(rows, 1):
            write_json(schedule, dict(version="zkfedlora/decoder-schedule/v3", round=number+1, **options))
            for name in LAYERS:
                d = work/name/f"round-{number}"
                if read_json(d/"plan.json") != expected[name] or int(row["round"]) != number:
                    raise RuntimeError("broken chain")
                value = name == "v_proj"
                rank = 5 if value and number > 1 else 4
                lift = value and number == 1
                vk = keys[f"v{rank}" if value else "out4"]/"vk.bin"
                avk = keys[f"{rank}-{rank+lift}"]/"vk.bin"
                tool = root/"minimum" if minimum and rank == 4 else root/f"switch{rank}"
                advance = "plan-next-lifted-round" if lift else "plan-next-aggregation-round"
                args = [vk, avk, d/"plan.json", d, schedule]
                next_plan = Path(tmp)/f"{name}-{number}.json"
                subprocess.run([tool, advance, *args, str(THRESHOLD), next_plan], env=env,
                               stdout=subprocess.DEVNULL, check=True)
                expected[name] = read_json(next_plan)
                if expected[name] != read_json(work/name/f"round-{number+1}"/"plan.json"):
                    raise RuntimeError("incorrect successor")
                clients = [adapter_from_json(read_json(d/f"submissions/client-{c}/step-{STEPS-1}/adapter.json"),
                                             rank=rank) for c in CLIENTS]
                candidate, squared, _ = aggregate("balanced", clients)
                lower = direct = ""
                if value and squared != int(row["pre_lift_squared"]):
                    raise RuntimeError("wrong pre-lift target")
                if lift:
                    target = weight_sum(clients).rows
                    lower = verify_bound(target, rank, THRESHOLD, propose_bound(target, rank, THRESHOLD))
                    factors = [(c.b.rows, c.a.rows) for c in clients]
                    small, _ = propose_dominance(target, factors, rank, THRESHOLD)
                    direct = verify_dominance(factors, rank, THRESHOLD, small)
                    candidate, squared = lift_value_target(clients, rank)
                    reject("lift_as_fixed", [tool, "plan-next-aggregation-round", *args, THRESHOLD, bad],
                           "fixed-rank chain")
                    reject("relaxed_threshold", [tool, advance, *args, THRESHOLD+1, bad], "threshold differs")
                if value and number == 2:
                    reject("fixed_as_lift", [tool, "plan-next-lifted-round", *args, THRESHOLD, bad],
                           "requires a lifted")
                    for field in ("parent_state", "initial_adapter"):
                        stale = Path(tmp)/"stale.json"
                        write_json(stale, {**read_json(d/"plan.json"), field: read_json(work/name/"round-1/plan.json")[field]})
                        reject("stale_"+field, [tool, "verify-decoder-round", vk, stale, d/"submissions", d/"result.json"],
                               "round needs 4 valid clients, accepted 0")
                if (encoded(candidate) != read_json(d/"candidate.json") or squared > THRESHOLD
                        or squared != int(row["v_squared" if value else "out_squared"])):
                    raise RuntimeError("SVD replay mismatch")
                records.append(dict(layer=name, round=number, input_rank=rank, output_rank=rank+lift,
                                    local_steps=STEPS*len(CLIENTS), lower_squared=lower, squared=squared,
                                    dominance_lower_squared=direct,
                                    successor=expected[name]["initial_adapter"], state=expected[name]["parent_state"]))
    if len(records) != 16 or len(negatives) != 5:
        raise RuntimeError("incomplete audit")
    append_csv(output/"audit.csv", records)
    append_csv(output/"negative_checks.csv", negatives)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    for arg in ("root", "work", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--minimum", action="store_true")
    replay(**vars(parser.parse_args()))
