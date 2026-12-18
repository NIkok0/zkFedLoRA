"""Counterfactual 0.002 -> 0.004 branch on two archived v_proj rounds."""
import json
import subprocess
import sys
from pathlib import Path

from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .phase5_bench import append_csv
from .rank_lower_bound import select_certificate
from .tinystories_aggregation_loop import CLIENTS, WEIGHTS, weight_sum
from .tinystories_dynamic_loop import ROOT, choose, encoded, read_json
from .tinystories_dynamic_panel import threshold
from .tinystories_federated_bench import adapter_from_json
from .tinystories_joint_projection_audit import canonical_hash, genesis_for
from .tinystories_minimum_policy import run
from .tinystories_svd_chain import policy, require_minimum_domain


def branch(root, folder):
    domain = read_json(ROOT/"results/tinystories_mandatory/domain.json")
    require_minimum_domain(domain)
    keys = policy(root, True)
    if any(sha256(keys[k]/"vk.bin") != domain["keys"][k] for k in ("4-5", "v4", "v5")):
        raise ValueError("prefix key mismatch")
    chain = root/"mandatory/v_proj"
    d = folder/"reduction"
    d.mkdir()
    tool, key = folder/"5-4/tool", folder/"5-4/keys"
    pin = sha256(key/"vk.bin")
    first, src = chain/"round-1", chain/"round-2"
    if read_json(first/"plan.json") != genesis_for("v_proj", canonical_hash(domain),
                                                    domain["bindings"]["v_proj"], domain["options"]):
        raise ValueError("unexpected initial round")
    for i in (2, 3):
        write_json(d/f"schedule-{i}.json", dict(version="zkfedlora/decoder-schedule/v3",
                                               round=i, **domain["options"]))
    run(root/"minimum", "plan-next-lifted-round", keys["v4"]/"vk.bin", keys["4-5"]/"vk.bin",
        first/"plan.json", first, d/"schedule-2.json", str(threshold(2)), d/"plan.json")
    if read_json(d/"plan.json") != read_json(src/"plan.json"):
        raise ValueError("broken 4-to-5 prefix")
    for name in ("result.json", "submissions"):
        (d/name).symlink_to((src/name).resolve())
    raw = [read_json(d/f"submissions/client-{c}/step-1/adapter.json") for c in CLIENTS]
    clients = [adapter_from_json(a, rank=5) for a in raw]
    candidate, upper = choose(clients, [4])
    w = select_certificate(weight_sum(clients).rows, [(a.b.rows, a.a.rows) for a in clients],
                           4, threshold(4), 5, (3,))
    if not w or not threshold(2) < upper <= threshold(4):
        raise ValueError("unexpected reduction interval")
    write_json(d/"candidate.json", encoded(candidate))
    write_json(d/"witness.json", dict(clients=raw, candidate=encoded(candidate)))
    write_json(d/"lower.json", w)
    run(tool, "plan-aggregation-error", d/"result.json", d/"candidate.json", *map(str, WEIGHTS),
        str(threshold(4)), d/"aggregation-plan.json")
    proof = d/"aggregation-proof.bin"
    ms = run(tool, "prove-minimum-rank", key, d/"aggregation-plan.json", d/"witness.json", d/"lower.json", proof)
    args = [keys["v5"]/"vk.bin", key/"vk.bin", d/"plan.json", d, d/"schedule-3.json"]
    cmd = "plan-next-reduced-round"
    if sha256(key/"vk.bin") != pin:
        raise ValueError("reduction key changed")
    for op, unit, msg in [(cmd, 2, "threshold differs"), ("plan-next-aggregation-round", 4, "fixed-rank chain"),
                          ("plan-next-lifted-round", 4, "requires a lifted")]:
        run(tool, op, *args, str(threshold(unit)), d/"bad.json", reject=msg)
        if (d/"bad.json").exists():
            raise ValueError("unauthorized successor")
    verify = run(tool, cmd, *args, str(threshold(4)), d/"next.json")
    nxt = read_json(d/"next.json")
    binding = json.loads(subprocess.check_output([root/"minimum", "projection-round-bindings",
                                                chain/"base.json", d/"candidate.json"]))
    if nxt["round"] != 3 or not binding.items() <= nxt.items():
        raise ValueError("rank-4 consumer mismatch")
    append_csv(folder/"branch.csv", [dict(seed=domain["seed"], prefix="4-5-4", upper=upper,
        threshold=threshold(4), lower=sum(w["bounds"]), prove_ms=ms, verify_advance_ms=verify,
        proof_bytes=proof.stat().st_size, rejected_controls=3, vk_sha256=pin, successor=nxt["initial_adapter"])])


if __name__ == "__main__":
    branch(*[Path(a).resolve() for a in sys.argv[1:]])
