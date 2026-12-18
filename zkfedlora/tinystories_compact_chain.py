"""Recompute joint training and authorize both compact projection chains before advancing."""
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from time import perf_counter

from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .rank_lower_bound import select_certificate
from .resident_prover import resident_decoder_prover
from .statement import StepContext
from .tinystories_aggregation_loop import CLIENTS, THRESHOLD, weight_sum
from .tinystories_dynamic_loop import ROOT, LAYERS, encoded, read_json, train
from .tinystories_joint_projection_audit import canonical_hash, checkpoint, genesis_for
from .tinystories_minimum_policy import run
from .tinystories_projection_bench import projection_witness
from .tinystories_svd_chain import require_minimum_domain


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fresh(path, value):
    if path.exists():
        require(read_json(path) == value, str(path))
    else:
        write_json(path, value)


def configure(root, work):
    domain = read_json(ROOT/"results/tinystories_mandatory/domain.json")
    require_minimum_domain(domain)
    tools = {4: work/"compact4", 5: root/"p23/current/compact5"}
    keys = {4: work/"keys4", 5: root/"p23/current/keys5",
            "4-4": root/"aggregation-closed-loop/gram-keys", "4-5": root/"min-keys",
            "5-5": root/"dyn/5-5/keys"}
    pins = {str(k): sha256(v/"vk.bin") for k, v in keys.items()}
    for label in ("4-4", "4-5", "5-5"):
        require(pins[label] == read_json(root/"dyn/pins.json")[label], label)
    domain.update(keys=pins, version="compact-joint-minimum/v1", protocol="ZBC1")
    fresh(work/"domain.json", domain)
    return domain, tools, keys


def advance_args(d, tool, local, agg, lift):
    return [tool, "plan-next-lifted-round" if lift else "plan-next-aggregation-round",
            local/"vk.bin", agg/"vk.bin", d/"plan.json", d, d/"schedule.json", str(THRESHOLD)]


def experiment(root, work):
    domain, tools, keys = configure(root, work)
    shared = canonical_hash(domain)
    plans = {n: genesis_for(n, shared, domain["bindings"][n], domain["options"]) for n in LAYERS}
    workers = {}
    evidence = {}
    (work/"zk.csv").unlink(missing_ok=True)

    def observer(i, bases):
        evidence.clear()
        checkpoint(i, shared, plans)

        def record(name, client, step, loss, start, x, g, result):
            rel = Path(name)/f"round-{i}"/f"client-{client}"/f"step-{step}"
            data = projection_witness(bases[name], start, x, g, result)
            old = read_json(root/"mandatory/private"/rel/"witness.json")
            require({k: v for k, v in data.items() if k != "salt"} ==
                    {k: v for k, v in old.items() if k != "salt"}, f"training drift {rel}")
            evidence[name, client, step] = data, encoded(result.updated)
        return record

    def gate(i, terminals, selected):
        require(len(evidence) == 16, "incomplete local steps")
        before = checkpoint(i, shared, plans)
        successors = {}
        for name in LAYERS:
            value = name == "v_proj"
            r, k = terminals[name][0].a.shape[0], selected[name].a.shape[0]
            require((r,k) == (((4 if i == 1 else 5),5) if value else (4,4)), "rank drift")
            tool, agg = tools[r], keys[f"{r}-{k}"]
            d = work/name/f"round-{i}"
            d.mkdir(parents=True, exist_ok=True)
            fresh(d/"plan.json", plans[name])
            fresh(d/"schedule.json", dict(version="zkfedlora/decoder-schedule/v3", round=i+1, **domain["options"]))
            require(encoded(selected[name]) == read_json(root/"dyn"/name/f"round-{i}/candidate.json"), "candidate drift")
            fresh(d/"candidate.json", encoded(selected[name]))
            step_times = []
            for client in CLIENTS:
                for step in (0,1):
                    data, adapter = evidence[name, client, step]
                    rel = Path(f"client-{client}")/f"step-{step}"
                    public, private = d/"submissions"/rel, work/"private"/name/d.name/rel
                    for path in (public,private):
                        path.mkdir(parents=True, exist_ok=True)
                    ctx = StepContext(bytes.fromhex(shared), i, client, step,
                                      bytes.fromhex(plans[name]["parent_state"])).encode()
                    (private/"context.bin").write_bytes(ctx)
                    witness, statement, proof = private/"witness.json", public/"statement.bin", public/"decoder.bin"
                    if witness.exists():
                        data["salt"] = read_json(witness)["salt"]
                    fresh(witness, data)
                    fresh(public/"adapter.json", adapter)
                    generated = private/"statement.tmp"
                    generated.unlink(missing_ok=True)
                    run(tool, "projection-statement", private/"context.bin", witness, generated)
                    if statement.exists():
                        require(statement.read_bytes() == generated.read_bytes(), "stale statement")
                    generated.replace(statement)
                    if not proof.exists():
                        if r not in workers:
                            workers[r] = stack.enter_context(resident_decoder_prover(
                                tool, keys[r], projection=True, timeout=1800))
                        tmp = private/"proof.tmp"
                        tmp.unlink(missing_ok=True)
                        start = perf_counter()
                        workers[r].prove(statement, witness, None, tmp)
                        elapsed = round(1000*(perf_counter()-start), 3)
                        write_json(private/"time.json", dict(ms=elapsed, digest=sha256(tmp)))
                        tmp.replace(proof)
                        print(i,name,client,step,elapsed,flush=True)
                    timing = read_json(private/"time.json")
                    require(timing["digest"] == sha256(proof), "changed bundle")
                    step_times.append(timing["ms"])
            result = d/"result.json"
            ms = run(tool, "verify-decoder-round" if result.exists() else "aggregate-decoder-round",
                     keys[r]/"vk.bin", d/"plan.json", d/"submissions", result)
            receipt = read_json(result)
            require(not receipt["rejected"] and [c["client_id"] for c in receipt["accepted"]] == list(CLIENTS),
                    "incomplete admission")
            plan = d/"aggregation-plan.json"
            if not plan.exists():
                run(tool, "plan-aggregation-error", result, d/"candidate.json", "1","1","1","1",str(THRESHOLD),plan)
            raw = [encoded(a) for a in terminals[name]]
            upper = dict(clients=raw, candidate=encoded(selected[name]))
            fresh(d/"upper.json", upper)
            cert = d/"aggregation-proof.bin"
            if not cert.exists():
                tmp = d/"cert.tmp"
                tmp.unlink(missing_ok=True)
                if value:
                    factors = [(a.b.rows, a.a.rows) for a in terminals[name]]
                    lower = select_certificate(weight_sum(terminals[name]).rows, factors, k, THRESHOLD, r, (3,))
                    require(lower, "rank lower bound inconclusive")
                    fresh(d/"lower.json", lower)
                    agg_tool = tool if r == 4 else root/"dyn/5-5/tool"
                    prove_ms = run(agg_tool,"prove-minimum-rank",agg,plan,d/"upper.json",d/"lower.json",tmp)
                else:
                    prove_ms = run(tool,"prove-aggregation-error",agg,plan,d/"upper.json",tmp)
                write_json(d/"cert-time.json",dict(ms=prove_ms))
                tmp.replace(cert)
            out = d/"next.tmp"
            out.unlink(missing_ok=True)
            verify_ms = run(*advance_args(d,tool,keys[r],agg,r!=k),out)
            successors[name] = read_json(out)
            fresh(d/"next.json",successors[name])
            out.unlink()
            if not (d/"metrics.json").exists():
                fresh(d/"metrics.json", dict(steps_ms=step_times, admit_ms=ms, advance_ms=verify_ms))
            print("accepted",i,name,flush=True)
        after = checkpoint(i+1,shared,successors)
        fresh(work/f"checkpoint-{i}.json",dict(before=before,after=after))
        plans.update(successors)

    with ExitStack() as stack:
        train(root, work, ("zk",), gate, observer)


if __name__ == "__main__":
    os.umask(0o077)
    experiment(*[Path(x).resolve() for x in sys.argv[1:]])
