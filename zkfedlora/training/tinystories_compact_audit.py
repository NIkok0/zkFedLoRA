"""Independent traversal from a separately retained compact experiment domain."""
import csv
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .tinystories_aggregation_loop import CLIENTS, THRESHOLD
from .tinystories_compact_chain import advance_args, require
from .tinystories_dynamic_loop import LAYERS, read_json
from .tinystories_joint_projection_audit import canonical_hash, checkpoint, genesis_for
from .tinystories_minimum_policy import run


def table(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def audit(root, work, anchor):
    domain = read_json(anchor)
    require(domain == read_json(work/"domain.json"), "unexpected domain")
    require(domain["threshold"] == THRESHOLD and domain["protocol"] == "ZBC1", "wrong policy")
    shared = canonical_hash(domain)
    tools = {4: work/"compact4", 5: root/"p23/current/compact5"}
    keys = {"4": work/"keys4", "5": root/"p23/current/keys5",
            "4-4": root/"aggregation-closed-loop/gram-keys", "4-5": root/"min-keys",
            "5-5": root/"dyn/5-5/keys"}
    for label, key in keys.items():
        require(sha256(key/"vk.bin") == domain["keys"][label], label)
    expected = {n: genesis_for(n, shared, domain["bindings"][n], domain["options"]) for n in LAYERS}
    payloads, steps, controls = [], [], []
    with TemporaryDirectory(dir=work) as tmp:
        scratch = Path(tmp)
        for i in range(1,9):
            before = checkpoint(i,shared,expected)
            for name in LAYERS:
                value = name == "v_proj"
                r = 5 if value and i > 1 else 4
                k = 5 if value else 4
                d = work/name/f"round-{i}"
                plan = read_json(d/"plan.json")
                require(plan == expected[name], "disconnected round")
                schedule = dict(version="zkfedlora/decoder-schedule/v3", round=i+1, **domain["options"])
                require(read_json(d/"schedule.json") == schedule, "schedule mismatch")
                args = advance_args(d, tools[r], keys[str(r)], keys[f"{r}-{k}"], r != k)
                derived = scratch/f"{name}-{i}.json"
                elapsed = run(*args,derived)
                successor = read_json(derived)
                require(successor == read_json(d/"next.json"), "bad successor")
                expected[name] = successor
                receipt = read_json(d/"result.json")
                agg = read_json(d/"aggregation-plan.json")
                require(agg["round_state"] == receipt["state_digest"], "wrong receipt binding")
                require(agg["candidate_digest"] == successor["initial_adapter"], "wrong initial adapter")
                require(not receipt["rejected"] and [x["client_id"] for x in receipt["accepted"]] == list(CLIENTS),
                        "missing client")
                sizes = dict(bundles=0,statements=0,uploads_json=0)
                for client in CLIENTS:
                    for step in (0,1):
                        sub = Path(f"client-{client}")/f"step-{step}"
                        folder = d/"submissions"/sub
                        proof = folder/"decoder.bin"
                        timing = read_json(work/"private"/name/d.name/sub/"time.json")
                        require(sha256(proof)==timing["digest"] and proof.read_bytes()[:4]==b"ZBC1", "wrong proof")
                        for key,file in zip(sizes,("decoder.bin","statement.bin","adapter.json"),strict=True):
                            sizes[key] += (folder/file).stat().st_size
                        steps.append(dict(round=i, layer=name, rank=r, client=client, step=step,
                                          proof_bytes=proof.stat().st_size, prove_ms=timing["ms"]))
                publication = {label:(d/file).stat().st_size for label,file in
                               (("plan","plan.json"),("receipt","result.json"),("agg_plan","aggregation-plan.json"),
                                ("agg_proof","aggregation-proof.bin"),("candidate","candidate.json"))}
                metrics = read_json(d/"metrics.json")
                payloads.append(dict(round=i,layer=name,r=r,k=k,**sizes,**publication,
                    upload=sum(sizes.values()),publication=sum(publication.values()),
                    transcript=sum(sizes.values())+sum(publication.values()),
                    lower=sum(read_json(d/"lower.json")["bounds"]) if value else 0,
                    admission_ms=metrics["admit_ms"],cert_ms=read_json(d/"cert-time.json")["ms"],
                    advance_ms=metrics["advance_ms"],reaudit_ms=elapsed,
                    parent=plan["parent_state"],successor=successor["parent_state"],
                    initial=plan["initial_adapter"],candidate_hash=successor["initial_adapter"]))
                if i == 2:
                    # Use a separate directory. Never mutate the audited chain.
                    bad = scratch/name
                    bad.mkdir()
                    for file in ("result.json","submissions","aggregation-plan.json","candidate.json"):
                        (bad/file).symlink_to(d/file)
                    (bad/"aggregation-proof.bin").symlink_to(root/"dyn"/name/d.name/"aggregation-proof.bin")
                    for case, replacement, reason in (
                        ("old_certificate", {5:bad}, "invalid aggregation error proof"),
                        ("wrong_threshold", {7:str(THRESHOLD-1)}, "aggregation threshold differs"),
                        ("old_parent", {4:root/"dyn"/name/d.name/"plan.json"}, "valid clients")):
                        negative = args.copy()
                        for index,new in replacement.items():
                            negative[index] = new
                        dest = scratch/f"{name}-{case}.json"
                        run(*negative,dest,reject=reason)
                        require(not dest.exists(),"invalid successor issued")
                        controls.append(dict(layer=name,case=case,rejected=1))
            after = checkpoint(i+1,shared,expected)
            require(read_json(work/f"checkpoint-{i}.json")==dict(before=before,after=after), "checkpoint mismatch")
            print("reaudited",i,after,flush=True)
        schedule_path = scratch/"schedule.json"
        write_json(schedule_path, dict(version="zkfedlora/decoder-chain/v3",
                   rounds=[read_json(work/f"out_proj/round-{i}/schedule.json") for i in range(1,8)]))
        run(tools[4],"verify-aggregation-chain",keys["4"]/"vk.bin",keys["4-4"]/"vk.bin",
            work/"out_proj/round-1/plan.json",schedule_path,str(THRESHOLD),work/"out_proj")
    table(work/"payloads.csv",payloads)
    table(work/"steps.csv",steps)
    table(work/"controls.csv",controls)


if __name__ == "__main__":
    os.umask(0o077)
    audit(*[Path(x).resolve() for x in sys.argv[1:]])
