"""Benchmark proof admission and FedAvg with reusable public client proofs."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory

from .decoder_rank_bench import verify_failure
from .decoder_round_smoke import write_json
from .phase5_bench import append_csv, profiled_child, reported_rss
from .resident_prover import resident_decoder_prover


CLIENT_COUNTS = (2, 4, 8, 16)
WORKER_COUNTS = (1, 2, 4)
PARALLEL_MODES = tuple((workers, False) for workers in WORKER_COUNTS)
REUSE_MODES = ((1, False), (4, False), (1, True), (4, True))


def worker_environment(env: dict[str, str], workers: int, reuse_parameters: bool = False) -> dict[str, str]:
    return {**env, "ZKFED_ROUND_VERIFY_WORKERS": str(workers),
            "ZKFED_ROUND_REUSE_PARAMETERS": str(int(reuse_parameters))}


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare_round(executable: Path, keys: Path, work: Path, env: dict[str, str]) -> None:
    count = max(CLIENT_COUNTS)
    fixture, submissions = work / "fixture", work / "submissions"
    profiled_child([str(executable), "decoder-round-fixture", str(fixture), str(count)], env)
    plan = json.loads((fixture / "round.json").read_text(encoding="utf-8"))
    if len(plan["clients"]) != count:
        raise RuntimeError("fixture has the wrong number of authorized clients")
    submissions.mkdir()
    with resident_decoder_prover(executable, keys, env=env) as prover:
        for i, client in enumerate(plan["clients"], 1):
            name = f"client-{client['client_id']}"
            source, public = fixture / "clients" / name, submissions / name
            public.mkdir()
            for filename in ("statement.bin", "adapter.json"):
                shutil.copy2(source / filename, public / filename)
            prover.prove(source / "statement.bin", source / "witness.json", source / "membership.json",
                         public / "decoder.bin")
            if i % 4 == 0:
                print(f"Prepared {i}/{count} public client proofs", flush=True)


def check_fedavg(receipt: dict, clients: list[dict], submissions: Path) -> None:
    ids = [client["client_id"] for client in clients]
    if [row["client_id"] for row in receipt["accepted"]] != ids or receipt["rejected"]:
        raise RuntimeError("unexpected round admission")
    updates = [json.loads((submissions / f"client-{id_}" / "adapter.json").read_text(encoding="utf-8"))
               for id_ in ids]
    count = len(updates)
    expected = {
        factor: [(2 * sum(column) + count) // (2 * count)
                 for column in zip(*(update[factor] for update in updates), strict=True)]
        for factor in ("a", "b")
    }
    if receipt["adapter"] != expected:
        raise RuntimeError("round receipt disagrees with independently averaged adapters")


def check_mixed_round(executable: Path, key: Path, work: Path, plan: dict, env: dict[str, str],
                      modes: tuple[tuple[int, bool], ...] = PARALLEL_MODES) -> None:
    mixed = work / "mixed-submissions"
    shutil.copytree(work / "submissions", mixed)
    ids = [client["client_id"] for client in plan["clients"]]
    replay_id, adapter_id, proof_id = ids[-3:]
    shutil.copy2(mixed / f"client-{ids[0]}" / "statement.bin", mixed / f"client-{replay_id}" / "statement.bin")
    adapter = mixed / f"client-{adapter_id}" / "adapter.json"
    content = json.loads(adapter.read_text(encoding="utf-8"))
    content["a"][0] += 1
    write_json(adapter, content)
    shutil.copy2(mixed / f"client-{ids[1]}" / "decoder.bin", mixed / f"client-{proof_id}" / "decoder.bin")

    plan_file = work / "mixed-plan.json"
    write_json(plan_file, {**plan, "min_accepted": len(ids) - 3, "clients": plan["clients"][::-1]})
    aggregate = [str(executable), "aggregate-decoder-round", str(key), str(plan_file), str(mixed)]
    expected = None
    for workers, reuse in modes:
        result = work / f"mixed-{workers}-{int(reuse)}.json"
        profiled_child([*aggregate, str(result)], worker_environment(env, workers, reuse))
        raw = result.read_bytes()
        if expected is None:
            expected = raw
        if raw != expected:
            raise RuntimeError("verification mode changed the mixed round result")
    receipt = json.loads(expected)
    rejected = [dict(client_id=client, reason=reason) for client, reason in
                ((replay_id, "unauthorized_statement"), (adapter_id, "adapter_mismatch"), (proof_id, "invalid_proof"))]
    if receipt["rejected"] != rejected:
        raise RuntimeError("mixed round did not reject the three expected submissions")
    check_fedavg({**receipt, "rejected": []}, plan["clients"][:-3], mixed)
    write_json(plan_file, {**plan, "min_accepted": len(ids)})
    blocked = work / "blocked.json"
    for workers, reuse in modes:
        verify_failure([*aggregate, str(blocked)], worker_environment(env, workers, reuse),
                       f"round needs {len(ids)} valid clients, accepted {len(ids) - 3}")
    if blocked.exists():
        raise RuntimeError("failed round published a result")
    print("Mixed admissions and threshold failures agreed in all verification modes", flush=True)


def measure(executable: Path, keys: Path, work: Path, output: Path, blocks: int, env: dict[str, str], *,
            compare_reuse: bool = False) -> None:
    submissions = work / "submissions"
    key = keys / "vk.bin"
    plan = json.loads((work / "fixture" / "round.json").read_text(encoding="utf-8"))
    proofs = [submissions / f"client-{client['client_id']}" / "decoder.bin" for client in plan["clients"]]
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    modes = REUSE_MODES if compare_reuse else PARALLEL_MODES
    metadata = dict(cpu=cpu, kernel=platform.release(), gomaxprocs=int(env["GOMAXPROCS"]),
                    clients=CLIENT_COUNTS, workers=sorted({workers for workers, _ in modes}),
                    verification_modes=[dict(workers=workers, reuse_parameters=reuse) for workers, reuse in modes],
                    blocks=blocks, warmups_per_configuration=1,
                    verifier_sha256=sha256(executable), vk_sha256=sha256(key), proof_sha256=[sha256(p) for p in proofs])
    (output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    for count in CLIENT_COUNTS:
        clients = plan["clients"][:count]
        plan_file = work / f"plan-{count}.json"
        write_json(plan_file, {**plan, "clients": clients, "min_accepted": count})
        aggregate = [str(executable), "aggregate-decoder-round", str(key), str(plan_file), str(submissions)]
        rows = {mode: [] for mode in modes}
        canonical = None
        canonical_result = None
        for block in range(blocks + 1):
            shift = block % len(modes)
            order = modes[shift:] + modes[:shift]
            for position, (workers, reuse) in enumerate(order, 1):
                result = work / f"round-{count}-{workers}-{int(reuse)}-{block}.json"
                _, elapsed, stderr = profiled_child([*aggregate, str(result)], worker_environment(env, workers, reuse))
                raw = result.read_bytes()
                if canonical is None:
                    canonical = raw
                    canonical_result = result
                    check_fedavg(json.loads(raw), clients, submissions)
                if canonical != raw:
                    raise RuntimeError("verification mode or trial changed the confirmed round result")
                if block:
                    fields = {"reuse_parameters": int(reuse)} if compare_reuse else {}
                    row = dict(clients=count, workers=workers, **fields, block=block, order=position, wall_ms=elapsed,
                               peak_rss_kib=reported_rss(stderr), receipt_sha256=hashlib.sha256(raw).hexdigest())
                    rows[(workers, reuse)].append(row)
                    append_csv(output / "round_trials.csv", [row])
        serial = statistics.median(row["wall_ms"] for row in rows[(1, False)])
        for (workers, reuse), trials in rows.items():
            elapsed = statistics.median(row["wall_ms"] for row in trials)
            fields = {"reuse_parameters": int(reuse)} if compare_reuse else {}
            append_csv(output / "round_medians.csv", [
                dict(clients=count, workers=workers, **fields, samples=len(trials), wall_ms=elapsed,
                     speedup=serial / elapsed, peak_rss_kib=statistics.median(row["peak_rss_kib"] for row in trials)),
            ])
        audit = [str(executable), "verify-decoder-round", str(key), str(plan_file), str(submissions),
                 str(canonical_result)]
        message, _, _ = profiled_child(audit, worker_environment(env, 4, compare_reuse))
        if f"ACCEPT ROUND 1 {json.loads(canonical)['state_digest']}" not in message:
            raise RuntimeError("parallel audit disagreed with the serial receipt")
        print(f"Compared verification modes and audited the same result for {count} clients", flush=True)
    check_mixed_round(executable, key, work, plan, env, modes)


def main(args: argparse.Namespace) -> None:
    if not 1 <= args.blocks <= 30 or args.threads < 1:
        raise ValueError("expected 1–30 blocks and positive thread count")
    executable, keys = args.executable.resolve(), args.keys.resolve()
    args.output.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads), "ZKFED_PROFILE_RSS": "1",
           "ZKFED_DECODER_MATRIX": "low-rank-batched"}
    with TemporaryDirectory(prefix="zkfed-round-parallel-") as directory:
        work = Path(directory)
        prepare_round(executable, keys, work, env)
        measure(executable, keys, work, args.output, args.blocks, env, compare_reuse=args.compare_reuse)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("executable", "keys", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--compare-reuse", action="store_true", help="compare rebuilding and reuse at one and four workers")
    main(parser.parse_args())
