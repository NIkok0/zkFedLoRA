"""Revalidate archived local proofs and issue fresh minimum-rank proofs before advancing."""
import sys
from pathlib import Path

from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .phase5_bench import append_csv
from .rank_lower_bound import select_certificate
from .tinystories_aggregation_loop import CLIENTS, THRESHOLD, weight_sum
from .tinystories_dynamic_loop import ROOT, LAYERS, encoded, read_json, train
from .tinystories_joint_projection_audit import canonical_hash, genesis_for
from .tinystories_minimum_policy import run
from .tinystories_svd_chain import policy, require_minimum_domain


def experiment(root, work):
    domain = read_json(ROOT/"results/tinystories_mandatory/domain.json")
    require_minimum_domain(domain)
    keys = policy(root, True)
    keys["5-5"] = work/"5-5/keys"
    pinned = dict(domain["keys"])
    pinned["5-5"] = sha256(keys["5-5"]/"vk.bin")
    write_json(work/"pins.json", pinned)
    expected = {n: genesis_for(n, canonical_hash(domain), domain["bindings"][n], domain["options"]) for n in LAYERS}

    def gate(i, terminals, selected):
        for name in LAYERS:
            value = name == "v_proj"
            r = terminals[name][0].a.shape[0]
            k = selected[name].a.shape[0]
            if (r, k) != ((4 if i == 1 else 5, 5) if value else (4, 4)):
                raise ValueError("shape outside the available proof archive")
            src = root/"mandatory"/name/f"round-{i}"
            d = work/name/f"round-{i}"
            d.mkdir(parents=True)
            for file in ("plan.json", "result.json", "candidate.json", "aggregation-plan.json", "submissions"):
                (d/file).symlink_to((src/file).resolve())
            if read_json(d/"plan.json") != expected[name] or read_json(d/"candidate.json") != encoded(selected[name]):
                raise ValueError("disconnected round or different output")
            raw = [encoded(a) for a in terminals[name]]
            if raw != [read_json(d/f"submissions/client-{c}/step-1/adapter.json") for c in CLIENTS]:
                raise ValueError("training differs from submitted adapters")
            label = f"{r}-{k}"
            local = f"v{r}" if value else "out4"
            for key in (local, label):
                if sha256(keys[key]/"vk.bin") != pinned[key]:
                    raise ValueError("key mismatch")
            tool = root/"minimum" if r == 4 else work/"5-5/tool"
            proof = d/"aggregation-proof.bin"
            schedule = d/"schedule.json"
            write_json(schedule, dict(version="zkfedlora/decoder-schedule/v3", round=i+1, **domain["options"]))
            args = [tool, "plan-next-lifted-round" if k != r else "plan-next-aggregation-round",
                    keys[local]/"vk.bin", keys[label]/"vk.bin", d/"plan.json"]
            if value:
                factors = [(a.b.rows, a.a.rows) for a in terminals[name]]
                w = select_certificate(weight_sum(terminals[name]).rows, factors, k, THRESHOLD, r, (3,))
                if not w:
                    raise ValueError("inconclusive rank")
                write_json(d/"lower.json", w)
                write_json(d/"upper.json", dict(clients=raw, candidate=encoded(selected[name])))
                elapsed = run(tool, "prove-minimum-rank", keys[label], d/"aggregation-plan.json",
                              d/"upper.json", d/"lower.json", proof)
                if i == 2:
                    run(*args, src, schedule, str(THRESHOLD), d/"bad.json", reject="invalid aggregation error proof")
                    if (d/"bad.json").exists():
                        raise ValueError("Gram-only proof authorized successor")
            else:
                proof.symlink_to((src/proof.name).resolve())
            verify = run(*args, d, schedule, str(THRESHOLD), d/"next.json")
            expected[name] = read_json(d/"next.json")
            if expected[name] != read_json(src.parent/f"round-{i+1}/plan.json"):
                raise ValueError("successor mismatch")
            if value:
                append_csv(work/"proofs.csv", [dict(round=i, input_rank=r, output_rank=k,
                    threshold=THRESHOLD, lower=sum(w["bounds"]), prove_ms=elapsed, verify_advance_ms=verify,
                    proof_bytes=proof.stat().st_size, vk_sha256=pinned[label],
                    successor=expected[name]["initial_adapter"], gram_control_rejected=int(i == 2))])

    train(root, work, ("zk",), gate)


if __name__ == "__main__":
    experiment(*[Path(x).resolve() for x in sys.argv[1:]])
