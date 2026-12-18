"""Verify the pinned seed-20261211 schedule from genesis across three runs."""
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .aggregation_error_bench import gram_squared
from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .phase5_bench import append_csv
from .tinystories_adaptive import ROOT, THRESHOLD, csv_rows
from .tinystories_aggregation_loop import CLIENTS, WEIGHTS, error_squared, weight_sum
from .tinystories_federated_bench import adapter_from_json, read_json
from .tinystories_joint_projection import LAYERS
from .tinystories_joint_projection_audit import genesis_for


def run(root, middle, tail, output):
    prefix = root / "joint-projection-paired-proof"
    authority = read_json(ROOT / "results/tinystories_joint_projection/proof_domain.json")
    options = {k: authority[k] for k in ("min_accepted", "local_steps", "clients")}
    schedule = dict(version="zkfedlora/decoder-schedule/v3", **options)
    pins = csv_rows(ROOT / "results/tinystories_rank_transition/transitions.csv")
    rows = [r for r in csv_rows(output / "adaptive.csv") if r["seed"] == "20261211"]
    if len(rows) != 8:
        raise ValueError("missing adaptive trace")
    env = dict(os.environ, GOMAXPROCS="4", ZKFED_ROUND_VERIFY_WORKERS="2", ZKFED_ROUND_REUSE_PARAMETERS="1")
    records = []
    with TemporaryDirectory() as tmp:
        for name in LAYERS:
            value = name == "v_proj"
            expected = genesis_for(name, authority["joint_run_id"], authority["layer_bindings"][name], options)
            for number, row in enumerate(rows, 1):
                location = prefix / "chains" if number <= 2 else middle if number <= 4 else tail
                d = location / name / f"round-{number}"
                rank = 5 if value and number >= 4 else 4
                lift = value and number == 3
                if (read_json(d / "plan.json") != expected or int(row["round"]) != number or
                        (value and (int(row["v_input"]), int(row["v_output"])) != (rank, rank+int(lift)))):
                    raise RuntimeError("unexpected transition")
                local = ("switch-local5" if rank == 5 else "joint-value-keys") if value else "closing-real-keys/linked"
                agg = "rank-lift-keys-5" if lift else "switch-agg5" if rank == 5 else "aggregation-closed-loop/gram-keys"
                vk, avk = root / local / "vk.bin", root / agg / "vk.bin"
                if number <= 2:
                    local_digest = authority["local_vk_sha256"][name]
                    agg_digest = authority["gram_vk_sha256"]
                else:
                    pin = next(p for p in pins if p["layer"] == name and int(p["round"]) == min(number, 4))
                    local_digest, agg_digest = pin["local_vk"], pin["agg_vk"]
                if sha256(vk) != local_digest or sha256(avk) != agg_digest:
                    raise RuntimeError("verification key mismatch")
                next_plan = Path(tmp) / f"{name}-{number+1}.json"
                config = Path(tmp) / "schedule.json"
                write_json(config, dict(schedule, round=number+1))
                subprocess.run([root/f"switch{rank}", "plan-next-lifted-round" if lift else "plan-next-aggregation-round",
                                vk, avk, d/"plan.json", d, config, str(THRESHOLD), next_plan],
                               env=env, check=True, stdout=subprocess.DEVNULL)
                expected = read_json(next_plan)
                clients = [adapter_from_json(read_json(d/f"submissions/client-{c}/step-1/adapter.json"), rank=rank)
                           for c in CLIENTS]
                candidate = adapter_from_json(read_json(d/"candidate.json"), rank=rank+int(lift))
                squared = error_squared(weight_sum(clients), candidate)
                if squared != gram_squared(clients, candidate, WEIGHTS) or squared != int(row["v_squared" if value else "out_squared"]):
                    raise RuntimeError("inconsistent Q16 residual")
                records.append(dict(round=number, layer=name, rank=rank, lift=int(lift), local_proofs=8,
                                    aggregation_bytes=(d/"aggregation-proof.bin").stat().st_size,
                                    squared=squared, successor=expected["initial_adapter"], state=expected["parent_state"],
                                    vk=sha256(vk), aggregation_vk=sha256(avk)))
    if abs(read_json(output/"evaluation.json")["nll"] - float(rows[-1]["heldout_nll"])) > 1e-12:
        raise RuntimeError("NLL mismatch")
    append_csv(output/"audit.csv", records)


if __name__ == "__main__":
    run(*(Path(p).resolve() for p in sys.argv[1:]))
