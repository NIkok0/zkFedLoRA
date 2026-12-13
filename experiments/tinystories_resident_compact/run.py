"""Re-prove one v_proj round using one private serial worker per rank."""
import csv
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from time import perf_counter

CLIENTS = (7, 9, 11, 13)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def elapsed(start):
    return round((perf_counter()-start)*1000, 3)


def save(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def verify_run(args, reject=False):
    start = perf_counter()
    result = subprocess.run(args, capture_output=True, text=True, timeout=600)
    require(result.returncode == (1 if reject else 0), str(args[1]) + ": " + result.stderr[-500:])
    return elapsed(start)


def trial(root, work, rank):
    require(rank in (5, 8), "unsupported rank")
    src = root / ("dyn" if rank == 5 else "p0/fixed8/chains") / "v_proj/round-2"
    private = root / ("mandatory" if rank == 5 else "p0/fixed8") / "private/v_proj/round-2"
    binary = work / f"compact{rank}"
    keys = work / f"keys{rank}"
    vk = keys / "vk.bin"
    out = work / f"run{rank}"
    out.mkdir(mode=0o700)
    subs = out / "submissions"
    plan = src / "plan.json"
    receipt = out / "result.json"
    rows = []
    start = perf_counter()
    with subprocess.Popen([binary, "serve-projection-prover", keys], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, bufsize=1) as proc:
        def request(obj):
            proc.stdin.write(json.dumps(obj)+"\n")
            return json.loads(proc.stdout.readline())
        try:
            require(json.loads(proc.stdout.readline()) == {"ready": True}, "worker not ready")
            ready = elapsed(start)
            print(rank, "ready", ready, flush=True)
            for client in CLIENTS:
                for step in (0, 1):
                    name = f"client-{client}/step-{step}"
                    old = src / "submissions" / name
                    dst = subs / name
                    dst.mkdir(parents=True)
                    for file in ("statement.bin", "adapter.json"):
                        shutil.copyfile(old / file, dst / file)
                    statement = dst / "statement.bin"
                    proof = dst / "decoder.bin"
                    req = dict(statement=str(statement), witness=str(private / name / "witness.json"),
                               bundle=str(proof))
                    start = perf_counter()
                    reply = request(req)
                    prove_ms = elapsed(start)
                    require(reply == {"ok": True}, str(reply))
                    raw = proof.read_bytes()
                    require(len(raw) == 7452 and raw[:4] == b"ZBC1", "compact size or magic")
                    require(struct.unpack_from(">II", raw, 1224) == (6056, 164), "proof sections")
                    verify_ms = verify_run([binary, "verify-linked", vk, statement, proof])
                    row = dict(rank=rank, client=client, step=step, old_bytes=(old/"decoder.bin").stat().st_size,
                               adapter_bytes=(dst/"adapter.json").stat().st_size, statement_bytes=statement.stat().st_size,
                               new_bytes=len(raw), prove_ms=prove_ms, verify_cli_ms=verify_ms)
                    print(row, flush=True)
                    rows.append(row)
                    if len(rows) == 1:
                        bad = request(dict(req, witness=str(out/"missing.json"), bundle=str(out/"invalid.bin")))
                        require(bad.get("error") and not bad.get("ok") and not (out/"invalid.bin").exists(),
                                "failed request handling")
        finally:
            proc.stdin.close()
        require(proc.wait(timeout=60) == 0, "worker exit")
    aggregate_ms = verify_run([binary, "aggregate-decoder-round", vk, plan, subs, receipt])
    audit_ms = verify_run([binary, "verify-decoder-round", vk, plan, subs, receipt])
    old_result = json.loads((src/"result.json").read_text())
    new = json.loads(receipt.read_text())
    require(not new["rejected"] and [x["client_id"] for x in new["accepted"]] == list(CLIENTS), "admission")
    for key in ("plan_digest", "parent_state", "adapter", "adapter_digest", "run_id", "round"):
        require(new[key] == old_result[key], key)
    require(new["state_digest"] != old_result["state_digest"], "stale state")
    for a, b in zip(old_result["accepted"], new["accepted"], strict=True):
        for key in ("client_id", "statement_digest", "adapter_digest"):
            require(a[key] == b[key], key)
        require(a["proof_digest"] != b["proof_digest"], "stale proof")
    first = subs/"client-7/step-0"
    path = first/"decoder.bin"
    original = path.read_bytes()
    bad = bytearray(original)
    bad[420] ^= 1
    # The selected client is mandatory. A new receipt must not be issued.
    try:
        for raw in (bad, (subs/"client-7/step-1/decoder.bin").read_bytes(),
                    (src/"submissions/client-7/step-0/decoder.bin").read_bytes()):
            path.write_bytes(raw)
            verify_run([binary, "verify-linked", vk, first/"statement.bin", path], reject=True)
            verify_run([binary, "aggregate-decoder-round", vk, plan, subs, out/"bad.json"], reject=True)
            require(not (out/"bad.json").exists(), "unexpected receipt")
    finally:
        path.write_bytes(original)
    verify_run([binary, "verify-decoder-round", vk, plan, subs, receipt])
    save(out/"steps.csv", rows)
    save(out/"round.csv", [dict(rank=rank, ready_ms=ready, aggregate_ms=aggregate_ms,
        audit_ms=audit_ms, accepted=len(new["accepted"]), rejected=len(new["rejected"]),
        adapter_digest=new["adapter_digest"], old_receipt_bytes=(src/"result.json").stat().st_size,
        new_receipt_bytes=receipt.stat().st_size)])


if __name__ == "__main__":
    os.umask(0o077)
    trial(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), int(sys.argv[3]))
