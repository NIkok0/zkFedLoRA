"""Zero-embed the archived 64x64 TinyStories lift for a 128-wide circuit smoke test.

The constructed receipt is a fixture, not evidence of 128-wide local training.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic

from .tinystories_aggregation_loop import THRESHOLD, weight_sum, error_squared
from .tinystories_federated_bench import read_json
from .decoder_round_smoke import write_json
from .rank_lower_bound import verify_dominance
from .aggregation_error_bench import gram_squared


def embed(raw):
    a, b = raw["a"], raw["b"]
    return dict(a=[x for j in range(0, len(a), 64) for x in a[j:j+64]+[0]*64], b=b+[0]*len(b))


def run(root, work, output):
    work.mkdir()
    tool = root/"sym128-r4"
    keys = root/"sym128keys"
    source = root/"mandatory/v_proj/round-1/private"
    data = read_json(source/"aggregation-witness.json")
    lower = read_json(source/"lower.json")
    lower["columns"] += [[0]*len(lower["columns"][0]) for _ in range(64)]
    clients = list(map(embed, data["clients"]))
    candidate = embed(data["candidate"])
    def call(*args):
        return subprocess.check_output([tool, *map(str, args)], text=True, env=dict(os.environ, GOMAXPROCS="4"))
    def parse(raw, rank):
        from .arithmetic import Matrix
        from .layer import Adapter
        def mat(values, width):
            return Matrix(tuple(tuple(values[i:i+width]) for i in range(0, len(values), width)))
        return Adapter(mat(raw["a"], 128), mat(raw["b"], rank))
    terms = [parse(c,4) for c in clients]
    value = parse(candidate,5)
    bound = verify_dominance([(t.b.rows,t.a.rows) for t in terms],4,THRESHOLD,lower)
    squared = error_squared(weight_sum(terms),value)
    if squared != gram_squared(terms,value,[1]*4) or not squared <= THRESHOLD < bound:
        raise RuntimeError("invalid padded lift")
    write_json(work/"base", [0]*(128*128))
    accepted = []
    for i, raw in enumerate(clients):
        write_json(work/"client", raw)
        digest = json.loads(call("projection-round-bindings", work/"base", work/"client"))["initial_adapter"]
        accepted.append(dict(client_id=i+1, adapter_digest=digest))
    receipt, plan, witness, lifted, directions, proof = (work/n for n in
        ("fixture", "plan", "witness", "candidate", "directions", "proof"))
    write_json(receipt, dict(state_digest=hashlib.sha256(b"zero-embedding-fixture/v1").hexdigest(), accepted=accepted))
    write_json(lifted,candidate)
    write_json(witness,dict(clients=clients,candidate=candidate))
    write_json(directions,lower)
    call("plan-aggregation-error", receipt, lifted, 1,1,1,1, THRESHOLD, plan)
    start = monotonic()
    call("prove-minimum-rank",keys,plan,witness,directions,proof)
    ready = monotonic()
    call("verify-aggregation-error",keys/"vk.bin",receipt,plan,lifted,proof)
    end = monotonic()
    write_json(output, dict(width=128,source_width=64,fixture="zero_embedding",rank=4,output_rank=5,
                            lower=bound,threshold=THRESHOLD,squared=squared,verified=True,
                            prove_s=ready-start,verify_s=end-ready,proof_bytes=proof.stat().st_size))


if __name__ == "__main__":
    run(*(Path(s).resolve() for s in sys.argv[1:]))
